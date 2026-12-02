import Foundation
import MLX
import MLXFast
import MLXNN

// Mistral's two-tower contrastive embedder (`model_type: mistral_contrastive`,
// mistralai/Mistral-Multimodal-Embed-1B): a text tower and a picture tower that write one
// space. This file holds the pieces both towers share and the text tower; the picture
// tower is in MistralContrastiveVision.swift. The upstream reference is the checkpoint's
// own modeling_mistral_contrastive.py, and every choice below follows it:
//
//   - RMSNorm normalises in float32, casts back, then scales by its weight.
//   - Rotary positions turn adjacent pairs (2i, 2i+1) of a head, computed in float32.
//   - SwiGLU: down(silu(gate(x)) * up(x)). No layer has a bias.
//   - Text: causal attention, a final norm, the hidden state at the EOS, a linear
//     projection, L2 normalisation in float32.
//
// The video path (temporal_encoder.*) is not ported; its weights stay in the snapshot.

// MARK: - Configuration

public struct MistralContrastiveConfiguration: Codable, Sendable {
  public var eosTokenId: Int
  public var projectionDim: Int

  public var textDim: Int
  public var textHeadDim: Int
  public var textIntermediateSize: Int
  public var textAttentionHeads: Int
  public var textHiddenLayers: Int
  public var textVocabularySize: Int
  public var textNormEps: Float
  public var textRopeTheta: Float

  public var visionDim: Int
  public var visionHeadDim: Int
  public var visionIntermediateSize: Int
  public var visionAttentionHeads: Int
  public var visionHiddenLayers: Int
  public var visionNormEps: Float
  public var visionRopeTheta: Float
  public var patchSize: Int
  public var spatialMergeSize: Int
  /// 3 when the config leaves it out.
  public var channels: Int?
  /// A norm between the patch convolution and the first block. True when left out.
  public var lnPre: Bool?

  enum CodingKeys: String, CodingKey {
    case eosTokenId = "eos_token_id"
    case projectionDim = "projection_dim"
    case textDim = "text_dim"
    case textHeadDim = "text_head_dim"
    case textIntermediateSize = "text_intermediate_size"
    case textAttentionHeads = "text_num_attention_heads"
    case textHiddenLayers = "text_num_hidden_layers"
    case textVocabularySize = "text_vocab_size"
    case textNormEps = "text_norm_eps"
    case textRopeTheta = "text_rope_theta"
    case visionDim = "vision_dim"
    case visionHeadDim = "vision_head_dim"
    case visionIntermediateSize = "vision_intermediate_size"
    case visionAttentionHeads = "vision_num_attention_heads"
    case visionHiddenLayers = "vision_num_hidden_layers"
    case visionNormEps = "vision_norm_eps"
    case visionRopeTheta = "vision_rope_theta"
    case patchSize = "patch_size"
    case spatialMergeSize = "spatial_merge_size"
    case channels = "num_channels"
    case lnPre = "ln_pre"
  }
}

// MARK: - Shared pieces

/// RMSNorm as the checkpoint was trained: the normalisation runs in float32 whatever the
/// weights are, the result is cast back, and only then scaled.
final class MistralRMSNorm: Module, UnaryLayer {
  let weight: MLXArray
  let eps: Float

  init(dimensions: Int, eps: Float) {
    self.weight = MLXArray.ones([dimensions])
    self.eps = eps
    super.init()
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let wide = x.asType(.float32)
    let normed = wide * rsqrt(mean(wide * wide, axis: -1, keepDims: true) + eps)
    return normed.asType(x.dtype) * weight
  }
}

/// The angle each position turns each pair of a head by: `cos` and `sin`, both
/// `[positions, headDim / 2]`, float32.
struct MistralRotary {
  let cos: MLXArray
  let sin: MLXArray

  init(angles: MLXArray) {
    self.cos = MLX.cos(angles)
    self.sin = MLX.sin(angles)
  }

  /// `1 / theta^(2i / headDim)` for `i` in `0 ..< headDim / 2`.
  static func frequencies(headDim: Int, theta: Float) -> MLXArray {
    let exponents = MLXArray(stride(from: 0, to: headDim, by: 2).map { Float($0) }) / Float(headDim)
    return 1 / pow(MLXArray(theta), exponents)
  }

  /// A sequence: position `p` turns pair `i` by `p * frequency[i]`.
  static func sequence(length: Int, headDim: Int, theta: Float) -> MistralRotary {
    let positions = MLXArray((0..<length).map { Float($0) })
    return MistralRotary(angles: outer(positions, frequencies(headDim: headDim, theta: theta)))
  }

  /// A patch grid in row-major order: the first half of a head's pairs turn by the row
  /// (the even frequencies), the second half by the column (the odd ones).
  static func grid(height: Int, width: Int, headDim: Int, theta: Float) -> MistralRotary {
    let all = frequencies(headDim: headDim, theta: theta)
    let quarter = headDim / 4
    let pairs = all.reshaped(quarter, 2)
    let byRow = outer(MLXArray((0..<height).map { Float($0) }), pairs[0..., 0])
    let byColumn = outer(MLXArray((0..<width).map { Float($0) }), pairs[0..., 1])
    let rows = broadcast(byRow.reshaped(height, 1, quarter), to: [height, width, quarter])
    let columns = broadcast(byColumn.reshaped(1, width, quarter), to: [height, width, quarter])
    return MistralRotary(
      angles: concatenated([rows, columns], axis: -1).reshaped(height * width, headDim / 2))
  }

  /// `x` is `[batch, heads, positions, headDim]`. Each adjacent pair is one complex
  /// number, multiplied by its position's unit rotation.
  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let shape = x.shape
    let pairs = x.asType(.float32).reshaped(shape[0], shape[1], shape[2], shape[3] / 2, 2)
    let real = pairs[.ellipsis, 0]
    let imaginary = pairs[.ellipsis, 1]
    let turned = stacked(
      [real * cos - imaginary * sin, real * sin + imaginary * cos], axis: -1)
    return turned.reshaped(shape).asType(x.dtype)
  }
}

final class MistralAttention: Module {
  let heads: Int
  let scale: Float

  @ModuleInfo(key: "q_proj") var queryProjection: Linear
  @ModuleInfo(key: "k_proj") var keyProjection: Linear
  @ModuleInfo(key: "v_proj") var valueProjection: Linear
  @ModuleInfo(key: "o_proj") var outputProjection: Linear

  init(dimensions: Int, heads: Int, headDim: Int) {
    self.heads = heads
    self.scale = pow(Float(headDim), -0.5)
    _queryProjection.wrappedValue = Linear(dimensions, heads * headDim, bias: false)
    _keyProjection.wrappedValue = Linear(dimensions, heads * headDim, bias: false)
    _valueProjection.wrappedValue = Linear(dimensions, heads * headDim, bias: false)
    _outputProjection.wrappedValue = Linear(heads * headDim, dimensions, bias: false)
    super.init()
  }

  func callAsFunction(_ x: MLXArray, rotary: MistralRotary, mask: MLXArray?) -> MLXArray {
    let (batch, length) = (x.dim(0), x.dim(1))
    func split(_ projected: MLXArray) -> MLXArray {
      projected.reshaped(batch, length, heads, -1).transposed(0, 2, 1, 3)
    }
    let output = MLXFast.scaledDotProductAttention(
      queries: rotary(split(queryProjection(x))),
      keys: rotary(split(keyProjection(x))),
      values: split(valueProjection(x)),
      scale: scale, mask: mask)
    return outputProjection(output.transposed(0, 2, 1, 3).reshaped(batch, length, -1))
  }
}

final class MistralFeedForward: Module, UnaryLayer {
  @ModuleInfo(key: "gate_proj") var gate: Linear
  @ModuleInfo(key: "up_proj") var up: Linear
  @ModuleInfo(key: "down_proj") var down: Linear

  init(dimensions: Int, hiddenDimensions: Int) {
    _gate.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
    _up.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
    _down.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
    super.init()
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    down(silu(gate(x)) * up(x))
  }
}

final class MistralBlock: Module {
  @ModuleInfo(key: "input_layernorm") var inputNorm: MistralRMSNorm
  @ModuleInfo(key: "self_attn") var attention: MistralAttention
  @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: MistralRMSNorm
  let mlp: MistralFeedForward

  init(dimensions: Int, heads: Int, headDim: Int, hiddenDimensions: Int, eps: Float) {
    _inputNorm.wrappedValue = MistralRMSNorm(dimensions: dimensions, eps: eps)
    _attention.wrappedValue = MistralAttention(dimensions: dimensions, heads: heads, headDim: headDim)
    _postAttentionNorm.wrappedValue = MistralRMSNorm(dimensions: dimensions, eps: eps)
    self.mlp = MistralFeedForward(dimensions: dimensions, hiddenDimensions: hiddenDimensions)
    super.init()
  }

  func callAsFunction(_ x: MLXArray, rotary: MistralRotary, mask: MLXArray?) -> MLXArray {
    let h = x + attention(inputNorm(x), rotary: rotary, mask: mask)
    return h + mlp(postAttentionNorm(h))
  }
}

// MARK: - Text tower

final class MistralContrastiveTextModel: Module {
  @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
  let layers: [MistralBlock]
  let norm: MistralRMSNorm
  @ModuleInfo(key: "text_projection") var projection: Linear

  let headDim: Int
  let ropeTheta: Float

  init(_ config: MistralContrastiveConfiguration) {
    precondition(config.textVocabularySize > 0)
    self.headDim = config.textHeadDim
    self.ropeTheta = config.textRopeTheta
    _embedTokens.wrappedValue = Embedding(
      embeddingCount: config.textVocabularySize, dimensions: config.textDim)
    self.layers = (0..<config.textHiddenLayers).map { _ in
      MistralBlock(
        dimensions: config.textDim, heads: config.textAttentionHeads,
        headDim: config.textHeadDim, hiddenDimensions: config.textIntermediateSize,
        eps: config.textNormEps)
    }
    self.norm = MistralRMSNorm(dimensions: config.textDim, eps: config.textNormEps)
    _projection.wrappedValue = Linear(config.textDim, config.projectionDim, bias: false)
    super.init()
  }

  /// Every position's hidden state after the final norm. A position sees itself and
  /// what is before it, so right padding never reaches a real token and needs no mask.
  func callAsFunction(_ inputIds: MLXArray) -> MLXArray {
    let length = inputIds.dim(1)
    var h = embedTokens(inputIds)
    let rotary = MistralRotary.sequence(length: length, headDim: headDim, theta: ropeTheta)
    let causal = tril(MLXArray.ones([length, length])) .> 0
    for layer in layers {
      h = layer(h, rotary: rotary, mask: causal)
    }
    return norm(h)
  }
}

/// `mistralai/Mistral-Multimodal-Embed-1B` and its conversions.
///
/// As an `EmbeddingModel` this is the text tower. The picture tower is read from the
/// same snapshot the first time a picture is embedded (`PictureEmbeddingModel`), so a
/// host that only embeds text never holds it.
///
/// One difference from upstream, on purpose. Upstream reads the hidden state at the
/// *first* EOS id in a row. A text that itself contains the EOS string (`</s>` closes a
/// strikethrough in HTML) would then be read at that point and everything after it
/// dropped. With an attention mask this reads the last real position instead, which is
/// the EOS the tokenizer's frame appends: the same position for every text that holds
/// no EOS of its own. Without a mask it reads the first EOS, as upstream does.
public final class MistralContrastiveModel: Module, EmbeddingModel {
  @ModuleInfo(key: "text_model") var textModel: MistralContrastiveTextModel
  public let configuration: MistralContrastiveConfiguration
  /// The picture tower, once asked for. Kept out of this module's parameter tree: the
  /// text load verifies every key, and a text-only host must not pay for these weights.
  let pictureTower = PictureTowerBox()

  public init(_ configuration: MistralContrastiveConfiguration) {
    self.configuration = configuration
    _textModel.wrappedValue = MistralContrastiveTextModel(configuration)
    super.init()
  }

  public func callAsFunction(
    _ inputIds: MLXArray, positionIds: MLXArray? = nil, tokenTypeIds: MLXArray? = nil,
    attentionMask: MLXArray? = nil
  ) -> EmbeddingModelOutput {
    let hidden = textModel(inputIds)
    let position: MLXArray
    if let attentionMask {
      position = maximum(sum(attentionMask.asType(.int32), axis: 1) - 1, MLXArray(Int32(0)))
    } else {
      position = argMax((inputIds .== MLXArray(Int32(configuration.eosTokenId))).asType(.int32), axis: 1)
    }
    let pooled = hidden[MLXArray.arange(inputIds.dim(0)), position]
    let embeds = normalizeEmbeddings(textModel.projection(pooled).asType(.float32))
    return EmbeddingModelOutput(hiddenStates: hidden, poolerOutput: nil, textEmbeds: embeds)
  }

  /// The text tower's weights only. The other towers and the contrastive temperature
  /// stay in the file: the loader verifies every key it is handed.
  public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
    weights.filter { $0.key.hasPrefix("text_model.") }
  }

  final class PictureTowerBox {
    var model: MistralContrastiveVisionModel?
    var layout = PicturePreprocessing.Layout.mistralContrastive
  }
}
