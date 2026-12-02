import Foundation
import MLX
import MLXFast
import MLXNN

// The picture tower of `mistral_contrastive`: a ViT with no learned positions (2D rotary
// angles built for each picture's own grid), a 2×2 patch merge, a max over the merged
// tokens, a linear projection. A picture of any size whose sides are multiples of
// patch × merge (28) goes through whole; nothing is padded or cropped.

/// Joins each 2×2 block of patches into one token. The joined vector is laid out as
/// PyTorch's `unfold` lays it out, (channel, row in block, column in block), which is
/// the order `merging_layer` was trained on.
final class MistralPatchMerger: Module {
  @ModuleInfo(key: "merging_layer") var mergingLayer: Linear
  let size: Int

  init(dimensions: Int, size: Int) {
    self.size = size
    _mergingLayer.wrappedValue = Linear(dimensions * size * size, dimensions, bias: false)
    super.init()
  }

  /// `x`: `[batch, gridHeight * gridWidth, dimensions]`, row-major.
  func callAsFunction(_ x: MLXArray, gridHeight: Int, gridWidth: Int) -> MLXArray {
    let (batch, dimensions) = (x.dim(0), x.dim(2))
    let blocks = x.reshaped(batch, gridHeight / size, size, gridWidth / size, size, dimensions)
      .transposed(0, 1, 3, 5, 2, 4)
      .reshaped(batch, -1, dimensions * size * size)
    return mergingLayer(blocks)
  }
}

public final class MistralContrastiveVisionModel: Module {
  @ModuleInfo(key: "patch_conv") var patchConv: Conv2d
  @ModuleInfo(key: "ln_pre") var preNorm: MistralRMSNorm?
  let layers: [MistralBlock]
  @ModuleInfo(key: "pre_mm_projector_norm") var mergerNorm: MistralRMSNorm
  @ModuleInfo(key: "patch_merger") var merger: MistralPatchMerger
  @ModuleInfo(key: "contrastive_pre_norm") var poolNorm: MistralRMSNorm
  @ModuleInfo(key: "visual_projection") var projection: Linear

  let headDim: Int
  let ropeTheta: Float
  let mergeSize: Int

  public init(_ config: MistralContrastiveConfiguration) {
    self.headDim = config.visionHeadDim
    self.ropeTheta = config.visionRopeTheta
    self.mergeSize = config.spatialMergeSize
    _patchConv.wrappedValue = Conv2d(
      inputChannels: config.channels ?? 3, outputChannels: config.visionDim,
      kernelSize: IntOrPair(config.patchSize), stride: IntOrPair(config.patchSize), bias: false)
    _preNorm.wrappedValue =
      (config.lnPre ?? true)
      ? MistralRMSNorm(dimensions: config.visionDim, eps: config.visionNormEps) : nil
    self.layers = (0..<config.visionHiddenLayers).map { _ in
      MistralBlock(
        dimensions: config.visionDim, heads: config.visionAttentionHeads,
        headDim: config.visionHeadDim, hiddenDimensions: config.visionIntermediateSize,
        eps: config.visionNormEps)
    }
    _mergerNorm.wrappedValue = MistralRMSNorm(dimensions: config.visionDim, eps: config.visionNormEps)
    _merger.wrappedValue = MistralPatchMerger(
      dimensions: config.visionDim, size: config.spatialMergeSize)
    _poolNorm.wrappedValue = MistralRMSNorm(dimensions: config.visionDim, eps: config.visionNormEps)
    _projection.wrappedValue = Linear(config.visionDim, config.projectionDim, bias: false)
    super.init()
  }

  /// `pixels`: `[batch, height, width, channels]`, normalised as `PicturePreprocessing`
  /// writes them, every picture the same size. Returns `[batch, projectionDim]`, unit
  /// length, float32.
  public func callAsFunction(_ pixels: MLXArray) -> MLXArray {
    var x = patchConv(pixels.asType(patchConv.weight.dtype))
    let (batch, gridHeight, gridWidth) = (x.dim(0), x.dim(1), x.dim(2))
    x = x.reshaped(batch, gridHeight * gridWidth, -1)
    if let preNorm { x = preNorm(x) }

    let rotary = MistralRotary.grid(
      height: gridHeight, width: gridWidth, headDim: headDim, theta: ropeTheta)
    for layer in layers {
      x = layer(x, rotary: rotary, mask: nil)
    }

    x = merger(mergerNorm(x), gridHeight: gridHeight, gridWidth: gridWidth)
    let pooled = poolNorm(x).max(axis: 1)
    return normalizeEmbeddings(projection(pooled).asType(.float32))
  }

  /// This tower's weights out of a whole snapshot, named as the module names them. The
  /// patch convolution arrives as PyTorch stores it, `[out, in, kH, kW]`, unless a
  /// conversion already moved the channels last.
  public static func sanitize(
    weights: [String: MLXArray], channels: Int = 3
  ) -> [String: MLXArray] {
    let prefix = "vision_model."
    var sanitized = [String: MLXArray]()
    for (key, value) in weights where key.hasPrefix(prefix) {
      let name = String(key.dropFirst(prefix.count))
      let channelsFirst = value.ndim == 4 && value.dim(1) == channels && value.dim(3) != channels
      sanitized[name] = channelsFirst ? value.transposed(0, 2, 3, 1) : value
    }
    return sanitized
  }
}

// MARK: - Pictures through the embedding model

extension MistralContrastiveModel: PictureEmbeddingModel {

  public var pictureTowerIsLoaded: Bool { pictureTower.model != nil }

  public var pictureLayout: PicturePreprocessing.Layout { pictureTower.layout }

  public func loadPictureTower(from modelDirectory: URL) throws {
    guard pictureTower.model == nil else { return }
    let directory = modelDirectory.resolvingSymlinksInPath()
    let layout = try PicturePreprocessing.Layout.read(
      from: directory, unit: configuration.patchSize * configuration.spatialMergeSize)
    let quantization = try JSONDecoder().decode(
      BaseConfiguration.self, from: Data(contentsOf: directory.appending(component: "config.json"))
    ).quantization

    let tower = MistralContrastiveVisionModel(configuration)
    let weights = MistralContrastiveVisionModel.sanitize(
      weights: try snapshotWeights(in: directory), channels: configuration.channels ?? 3)
    try install(weights, in: tower, quantization: quantization)
    pictureTower.layout = layout
    pictureTower.model = tower
  }

  public func embedPictures(_ pixels: MLXArray) throws -> MLXArray {
    guard let tower = pictureTower.model else {
      throw EmbedderError(message: "the picture tower is not loaded")
    }
    return tower(pixels)
  }
}
