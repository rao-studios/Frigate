//
//  NemoChonk.swift
//  Frigate
//
//  Port of https://github.com/dsif2012/mlx-lm/tree/add-nemochonk/mlx_lm/models/nemochonk
//  Mistral 5 Nano (NemoChonk-95B-A7B): hybrid GDP linear attention + DSA sparse
//  attention + shortcut latent MoE with 3-stream wide residuals.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configuration

public struct NemoChonkConfiguration: Codable, Sendable {
    public var modelType: String = "nemochonk"
    public var vocabSize: Int = 262144
    public var hiddenSize: Int = 3072
    public var intermediateSize: Int = 12288
    public var numHiddenLayers: Int = 72
    public var numAttentionHeads: Int = 16
    public var numKeyValueHeads: Int = 1
    public var headDim: Int = 256
    public var rmsNormEps: Float = 1e-5
    public var maxPositionEmbeddings: Int = 1048576
    public var tieWordEmbeddings: Bool = false
    public var hybridLayerPattern: String =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    public var squaredReluTanhClampScale: Float = 16.0
    public var unembLogitsInFp32: Bool = true

    // Mistral params.json aliases.
    public var dim: Int?
    public var hiddenDim: Int?
    public var nLayers: Int?
    public var nHeads: Int?
    public var nKvHeads: Int?
    public var normEps: Float?
    public var tiedEmbeddings: Bool?

    // Parsed decoder block specs, e.g. ["M-", "M-", "M", "*E", "ME", ...].
    public private(set) var blocks: [String] = []

    // Resolved GDP fields.
    public private(set) var gdpNQkHeads: Int = 24
    public private(set) var gdpNVHeads: Int = 24
    public private(set) var gdpQkHeadDim: Int = 128
    public private(set) var gdpVHeadDim: Int = 64
    public private(set) var gdpConvKernelSize: Int = 4
    public private(set) var gdpNumHouseholder: Int = 3
    public private(set) var gdpDecayLowerBound: Float?

    // Resolved DSA fields.
    public private(set) var dsaTopk: Int = 2048
    public private(set) var dsaNHeads: Int = 4
    public private(set) var dsaHeadDim: Int = 128
    public private(set) var dsaNormEps: Float = 1e-6

    // Resolved MoE fields.
    public private(set) var moeNumExperts: Int = 512
    public private(set) var moeNumExpertsPerTok: Int = 10
    public private(set) var moeRoutedScale: Float = 3.16
    public private(set) var moeExpertHiddenDim: Int = 4096
    public private(set) var moeExpertLatentDim: Int = 768
    public private(set) var moeNumSharedExperts: Int = 1
    public private(set) var moeRenormStrategy: String = "NORMALIZED_SIGMOID"
    public private(set) var moeRouterBiasSpace: String = "score"
    public private(set) var moeUseLoadBalancingBias: Bool = true

    // Resolved wide-residual fields.
    public private(set) var numResiduals: Int = 3
    public private(set) var maxForget: Float = 0.1

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case maxPositionEmbeddings = "max_position_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case hybridLayerPattern = "hybrid_layer_pattern"
        case squaredReluTanhClampScale = "squared_relu_tanh_clamp_scale"
        case unembLogitsInFp32 = "unemb_logits_in_fp32"
        case gdp, dsa, moe, residual
        case dim, hiddenDim = "hidden_dim", nLayers = "n_layers"
        case nHeads = "n_heads", nKvHeads = "n_kv_heads"
        case normEps = "norm_eps", tiedEmbeddings = "tied_embeddings"
        // mistral_large5 wrapper: the language model config nests under text_config.
        case textConfig = "text_config"
        // mistral_large5 flat schema keys (used when nested gdp/dsa/moe are absent).
        case activationTanhClampScale = "activation_tanh_clamp_scale"
        case numResidualStreams = "num_residual_streams"
        case wideResidualMaxForget = "wide_residual_max_forget"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case linearNumHouseholder = "linear_num_householder"
        case linearDecayLowerBound = "linear_decay_lower_bound"
        case nRoutedExperts = "n_routed_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case moeIntermediateSize = "moe_intermediate_size"
        case moeLatentSize = "moe_latent_size"
        case nSharedExperts = "n_shared_experts"
        case routedScalingFactor = "routed_scaling_factor"
        case useLoadBalancingBias = "use_load_balancing_bias"
        case routerBiasSpace = "router_bias_space"
        case scoringFunc = "scoring_func"
        case normTopkProb = "norm_topk_prob"
        case indexTopk = "index_topk"
        case indexNHeads = "index_n_heads"
        case indexHeadDim = "index_head_dim"
        case indexerNormEps = "indexer_norm_eps"
        case vHeadDim = "v_head_dim"
    }

    public init(from decoder: Decoder) throws {
        let top = try decoder.container(keyedBy: CodingKeys.self)
        // mistral_large5 wraps the language model config in `text_config`; rao-studios
        // NanoChonk puts everything at the top level. Decode from whichever holds the fields.
        let c: KeyedDecodingContainer<CodingKeys>
        if let textConfig = try? top.nestedContainer(keyedBy: CodingKeys.self, forKey: .textConfig) {
            c = textConfig
            modelType = try top.decodeIfPresent(String.self, forKey: .modelType) ?? "mistral_large5"
        } else {
            c = top
            modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "nemochonk"
        }

        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 262144
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 3072
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 12288
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 72
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 1
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? 256
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 1048576
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        hybridLayerPattern = try c.decodeIfPresent(String.self, forKey: .hybridLayerPattern)
            ?? "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        // Flat schema names the clamp scale differently.
        squaredReluTanhClampScale = try c.decodeIfPresent(Float.self, forKey: .squaredReluTanhClampScale)
            ?? c.decodeIfPresent(Float.self, forKey: .activationTanhClampScale) ?? 16.0
        unembLogitsInFp32 = try c.decodeIfPresent(Bool.self, forKey: .unembLogitsInFp32) ?? true

        // params.json aliases.
        dim = try c.decodeIfPresent(Int.self, forKey: .dim)
        hiddenDim = try c.decodeIfPresent(Int.self, forKey: .hiddenDim)
        nLayers = try c.decodeIfPresent(Int.self, forKey: .nLayers)
        nHeads = try c.decodeIfPresent(Int.self, forKey: .nHeads)
        nKvHeads = try c.decodeIfPresent(Int.self, forKey: .nKvHeads)
        normEps = try c.decodeIfPresent(Float.self, forKey: .normEps)
        tiedEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tiedEmbeddings)

        if let dim { hiddenSize = dim }
        if let hiddenDim { intermediateSize = hiddenDim }
        if let nLayers { numHiddenLayers = nLayers }
        if let nHeads { numAttentionHeads = nHeads }
        if let nKvHeads { numKeyValueHeads = nKvHeads }
        if let normEps { rmsNormEps = normEps }
        if let tiedEmbeddings { tieWordEmbeddings = tiedEmbeddings }

        blocks = Self.parseBlocks(hybridLayerPattern)

        // Resolve nested configuration blocks (rao-studios schema).
        if let gdpDict = try? c.nestedContainer(keyedBy: GDPCodingKeys.self, forKey: .gdp) {
            gdpNQkHeads = try gdpDict.decodeIfPresent(Int.self, forKey: .nQkHeads) ?? 24
            gdpNVHeads = try gdpDict.decodeIfPresent(Int.self, forKey: .nVHeads) ?? 24
            gdpQkHeadDim = try gdpDict.decodeIfPresent(Int.self, forKey: .qkHeadDim) ?? 128
            gdpVHeadDim = try gdpDict.decodeIfPresent(Int.self, forKey: .vHeadDim) ?? 64
            gdpConvKernelSize = try gdpDict.decodeIfPresent(Int.self, forKey: .convKernelSize) ?? 4
            gdpNumHouseholder = try gdpDict.decodeIfPresent(Int.self, forKey: .numHouseholder) ?? 3
            if let decayDict = try? gdpDict.nestedContainer(keyedBy: DecayCodingKeys.self, forKey: .decay) {
                gdpDecayLowerBound = try decayDict.decodeIfPresent(Float.self, forKey: .lowerBound)
            }
        } else {
            // Flat schema (mistral_large5): GDP fields are top-level `linear_*` keys.
            gdpNQkHeads = try c.decodeIfPresent(Int.self, forKey: .linearNumKeyHeads) ?? 24
            gdpNVHeads = try c.decodeIfPresent(Int.self, forKey: .linearNumValueHeads) ?? 24
            gdpQkHeadDim = try c.decodeIfPresent(Int.self, forKey: .linearKeyHeadDim) ?? 128
            gdpVHeadDim = try c.decodeIfPresent(Int.self, forKey: .linearValueHeadDim) ?? 64
            gdpConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
            gdpNumHouseholder = try c.decodeIfPresent(Int.self, forKey: .linearNumHouseholder) ?? 3
            gdpDecayLowerBound = try c.decodeIfPresent(Float.self, forKey: .linearDecayLowerBound)
        }

        if let dsaDict = try? c.nestedContainer(keyedBy: DSACodingKeys.self, forKey: .dsa) {
            dsaTopk = try dsaDict.decodeIfPresent(Int.self, forKey: .topk) ?? 2048
            dsaNHeads = try dsaDict.decodeIfPresent(Int.self, forKey: .nHeads) ?? 4
            dsaHeadDim = try dsaDict.decodeIfPresent(Int.self, forKey: .headDim) ?? 128
            dsaNormEps = try dsaDict.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-6
        } else {
            // Flat schema: DSA indexer fields are top-level `index_*` keys.
            dsaTopk = try c.decodeIfPresent(Int.self, forKey: .indexTopk) ?? 2048
            dsaNHeads = try c.decodeIfPresent(Int.self, forKey: .indexNHeads) ?? 4
            dsaHeadDim = try c.decodeIfPresent(Int.self, forKey: .indexHeadDim) ?? 128
            dsaNormEps = try c.decodeIfPresent(Float.self, forKey: .indexerNormEps) ?? 1e-6
        }

        if let moeDict = try? c.nestedContainer(keyedBy: MoECodingKeys.self, forKey: .moe) {
            moeNumExperts = try moeDict.decodeIfPresent(Int.self, forKey: .numExperts) ?? 512
            moeNumExpertsPerTok = try moeDict.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 10
            moeRoutedScale = try moeDict.decodeIfPresent(Float.self, forKey: .routedScale) ?? 3.16
            moeExpertHiddenDim = try moeDict.decodeIfPresent(Int.self, forKey: .expertHiddenDim) ?? 4096
            moeExpertLatentDim = try moeDict.decodeIfPresent(Int.self, forKey: .expertLatentDim) ?? 768
            moeNumSharedExperts = try moeDict.decodeIfPresent(Int.self, forKey: .numSharedExperts) ?? 1
            moeRenormStrategy = try moeDict.decodeIfPresent(String.self, forKey: .renormStrategy) ?? "NORMALIZED_SIGMOID"
            moeRouterBiasSpace = try moeDict.decodeIfPresent(String.self, forKey: .routerBiasSpace) ?? "score"
            moeUseLoadBalancingBias = try moeDict.decodeIfPresent(Bool.self, forKey: .useLoadBalancingBias) ?? true
        } else {
            // Flat schema: MoE fields are top-level keys.
            moeNumExperts = try c.decodeIfPresent(Int.self, forKey: .nRoutedExperts) ?? 512
            moeNumExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 10
            moeRoutedScale = try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 3.16
            moeExpertHiddenDim = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 4096
            moeExpertLatentDim = try c.decodeIfPresent(Int.self, forKey: .moeLatentSize) ?? 768
            moeNumSharedExperts = try c.decodeIfPresent(Int.self, forKey: .nSharedExperts) ?? 1
            // norm_topk_prob: true maps to NORMALIZED_SIGMOID renorm strategy.
            let normTopk = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
            moeRenormStrategy = normTopk ? "NORMALIZED_SIGMOID" : "SIGMOID"
            moeRouterBiasSpace = try c.decodeIfPresent(String.self, forKey: .routerBiasSpace) ?? "score"
            moeUseLoadBalancingBias = try c.decodeIfPresent(Bool.self, forKey: .useLoadBalancingBias) ?? true
        }

        if let residualDict = try? c.nestedContainer(keyedBy: ResidualCodingKeys.self, forKey: .residual),
           let wrDict = try? residualDict.nestedContainer(keyedBy: WideResidualCodingKeys.self, forKey: .wideResidual) {
            numResiduals = try wrDict.decodeIfPresent(Int.self, forKey: .numResiduals) ?? 3
            if let retentionDict = try? wrDict.nestedContainer(keyedBy: RetentionCodingKeys.self, forKey: .retention) {
                maxForget = try retentionDict.decodeIfPresent(Float.self, forKey: .maxForget) ?? 0.1
            }
        } else {
            // Flat schema: wide-residual fields are top-level keys.
            numResiduals = try c.decodeIfPresent(Int.self, forKey: .numResidualStreams) ?? 3
            maxForget = try c.decodeIfPresent(Float.self, forKey: .wideResidualMaxForget) ?? 0.1
        }
    }

    private enum GDPCodingKeys: String, CodingKey {
        case nQkHeads = "n_qk_heads", nVHeads = "n_v_heads"
        case qkHeadDim = "qk_head_dim", vHeadDim = "v_head_dim"
        case convKernelSize = "conv_kernel_size", numHouseholder = "num_householder"
        case decay
    }
    private enum DecayCodingKeys: String, CodingKey { case lowerBound = "lower_bound" }
    private enum DSACodingKeys: String, CodingKey {
        case topk, nHeads = "n_heads", headDim = "head_dim", normEps = "norm_eps"
    }
    private enum MoECodingKeys: String, CodingKey {
        case numExperts = "num_experts", numExpertsPerTok = "num_experts_per_tok"
        case routedScale = "routed_scale", expertHiddenDim = "expert_hidden_dim"
        case expertLatentDim = "expert_latent_dim", numSharedExperts = "num_shared_experts"
        case renormStrategy = "renorm_strategy", routerBiasSpace = "router_bias_space"
        case useLoadBalancingBias = "use_load_balancing_bias"
    }
    private enum ResidualCodingKeys: String, CodingKey { case wideResidual = "wide_residual" }
    private enum WideResidualCodingKeys: String, CodingKey {
        case numResiduals = "num_residuals", retention
    }
    private enum RetentionCodingKeys: String, CodingKey { case maxForget = "max_forget" }

    /// Encodes only the primary configuration fields.  The resolved nested
    /// fields (gdpNQkHeads, blocks, etc.) are derived on decode and are not
    /// written back.
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(intermediateSize, forKey: .intermediateSize)
        try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
        try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encode(hybridLayerPattern, forKey: .hybridLayerPattern)
        try c.encode(squaredReluTanhClampScale, forKey: .squaredReluTanhClampScale)
        try c.encode(unembLogitsInFp32, forKey: .unembLogitsInFp32)
    }

    /// Parses the hybrid layer pattern into decoder block specs.
    /// Each block is a mixer symbol (`M` = GDP linear attention, `*` = DSA full
    /// attention) followed by an optional FFN symbol (`-` = dense, `E` = MoE).
    static func parseBlocks(_ pattern: String) -> [String] {
        var blocks: [String] = []
        var i = pattern.startIndex
        while i < pattern.endIndex {
            let ch = pattern[i]
            guard ch == "M" || ch == "*" else {
                i = pattern.index(after: i)
                continue
            }
            var block = String(ch)
            i = pattern.index(after: i)
            if i < pattern.endIndex {
                let next = pattern[i]
                if next == "-" || next == "E" {
                    block.append(next)
                    i = pattern.index(after: i)
                }
            }
            blocks.append(block)
        }
        return blocks
    }

    static func isLinear(_ block: String) -> Bool { block.contains("M") }
    static func hasDense(_ block: String) -> Bool { block.contains("-") }
    static func hasMoE(_ block: String) -> Bool { block.contains("E") }
}

// MARK: - Activation

/// Fused clamped squared ReLU Metal kernel: `relu(limit * tanh(x / limit))^2` in one launch.
/// Ported from PaulWCZ/nemochonk_mlx (`_CLAMPED_RELU2_SRC`). Replaces 4 separate MLX ops
/// (multiply, tanh, maximum, multiply) with a single elementwise kernel dispatch.
private let clampedRelu2KernelSource = """
    uint elem = thread_position_in_grid.x;
    if (elem >= n_elems) return;
    float x = float(inp[elem]);
    float s = float(scale);
    float c = s * metal::precise::tanh(x / s);
    T ct = T(c);
    float r = metal::max(0.0f, float(ct));
    out[elem] = T(r * r);
"""

private let clampedRelu2Kernel: MLXFast.MLXFastKernel? = {
    #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        return MLXFast.metalKernel(
            name: "nemochonk_clamped_relu2",
            inputNames: ["inp", "n_elems", "scale"],
            outputNames: ["out"],
            source: clampedRelu2KernelSource,
            ensureRowContiguous: true
        )
    #else
        return nil
    #endif
}()

/// Clamped squared ReLU: `relu(limit * tanh(x / limit))^2`.
/// Uses the fused Metal kernel when available, falling back to separate MLX ops.
private func clampedSquaredRelu(_ x: MLXArray, limit: Float) -> MLXArray {
    // DIAGNOSTIC: Metal kernel disabled to isolate garbage output cause.
    // if limit > 0, x.size > 0, let kernel = clampedRelu2Kernel {
    //     let results = kernel(
    //         [x, MLXArray(Int32(x.size)), MLXArray(limit)],
    //         template: [("T", x.dtype)],
    //         grid: (x.size, 1, 1),
    //         threadGroup: (min(256, max(1, x.size)), 1, 1),
    //         outputShapes: [x.shape],
    //         outputDTypes: [x.dtype]
    //     )
    //     return results[0]
    // }
    var x = x
    if limit > 0 {
        x = limit * tanh(x * (1.0 / limit))
    }
    x = maximum(x, MLXArray(0.0))
    return x * x
}

// MARK: - Wide Residual

/// Reads a sublayer's input from the residual streams (weighted sum + RMSNorm)
/// and writes its output back (retention + write update).
final class WideResidualConnection: Module {
    @ParameterInfo(key: "read_weight") var readWeight: MLXArray
    @ParameterInfo(key: "write_weight") var writeWeight: MLXArray
    @ParameterInfo(key: "retain_weight") var retainWeight: MLXArray

    init(numResiduals: Int) {
        self._readWeight.wrappedValue = MLXArray.ones([numResiduals], dtype: .float32) / Float(numResiduals)
        self._writeWeight.wrappedValue = MLXArray.ones([numResiduals], dtype: .float32)
        self._retainWeight.wrappedValue = MLXArray.ones([numResiduals], dtype: .float32)
        super.init()
    }

    /// Weighted sum of streams along the residual axis, then RMSNorm.
    func read(_ streams: MLXArray, norm: RMSNorm) -> MLXArray {
        let w = readWeight.asType(streams.dtype)[.newAxis, .newAxis, .ellipsis, .newAxis]
        let mixed = (streams * w).sum(axis: 2)
        return MLXFast.rmsNorm(mixed, weight: norm.weight, eps: norm.eps)
    }

    /// Retain old streams and add the write-weighted update.
    func write(_ streams: MLXArray, update: MLXArray) -> MLXArray {
        let r = retainWeight.asType(streams.dtype)[.newAxis, .newAxis, .ellipsis, .newAxis]
        let w = writeWeight.asType(streams.dtype)[.newAxis, .newAxis, .ellipsis, .newAxis]
        return streams * r + update.expandedDimensions(axis: 2) * w
    }
}

/// Wide-residual read + RMSNorm without a connection module (used for the
/// shortcut read in MoE layers and the final head readout).
private func wideReadNorm(
    _ streams: MLXArray, readWeight: MLXArray, normWeight: MLXArray, eps: Float
) -> MLXArray {
    let w = readWeight.asType(streams.dtype)[.newAxis, .newAxis, .ellipsis, .newAxis]
    let mixed = (streams * w).sum(axis: 2)
    return MLXFast.rmsNorm(mixed, weight: normWeight, eps: eps)
}

// MARK: - GDP Helpers

/// Computes the per-token decay gate: `exp(-exp(A_log) * softplus(a + dt_bias))`.
private func computeG(_ aLog: MLXArray, _ a: MLXArray, _ dtBias: MLXArray) -> MLXArray {
    exp(-exp(aLog.asType(.float32)) * softplus(a + dtBias))
}

/// L2-normalizes q/k and folds the `headDim**-0.5` readout scale into q.
private func normalizeQK(
    _ q: MLXArray, _ k: MLXArray, invScale: Float, eps: Float
) -> (MLXArray, MLXArray) {
    let rmsEps = eps * invScale * invScale
    let qNorm = (invScale * invScale) * MLXFast.rmsNorm(
        q, weight: MLXArray.ones([q.dim(-1)], dtype: q.dtype), eps: rmsEps)
    let kNorm = invScale * MLXFast.rmsNorm(
        k, weight: MLXArray.ones([k.dim(-1)], dtype: k.dtype), eps: rmsEps)
    return (qNorm, kNorm)
}

/// One recurrent gated-delta step.
///
/// Shapes: q, k: [B, H, Dk]; v: [B, H, Dv]; g: [B, H]; beta: [B, H];
/// state: [B, H, Dv, Dk]. Returns y: [B, H, Dv] and the new state.
private func gatedDeltaStep(
    _ q: MLXArray, _ k: MLXArray, _ v: MLXArray,
    _ g: MLXArray, _ beta: MLXArray, _ state: MLXArray
) -> (MLXArray, MLXArray) {
    var state = state * g[.ellipsis, .newAxis, .newAxis]
    let kvMem = (state * k.expandedDimensions(axis: 2)).sum(axis: -1)
    let delta = (v - kvMem) * beta[.ellipsis, .newAxis]
    state = state + k.expandedDimensions(axis: 2) * delta[.ellipsis, .newAxis]
    let y = (state * q.expandedDimensions(axis: 2)).sum(axis: -1)
    return (y.asType(q.dtype), state)
}

/// Ops-based gated delta recurrence over the sequence (sequential loop).
///
/// Shapes: q, k: [B, T, Hk, Dk]; v: [B, T, Hv, Dv]; g: [B, T, Hv];
/// beta: [B, T, Hv]; state: [B, Hv, Dv, Dk].
private func gatedDeltaOps(
    _ q: MLXArray, _ k: MLXArray, _ v: MLXArray,
    _ g: MLXArray, _ beta: MLXArray, _ state: MLXArray?
) -> (MLXArray, MLXArray) {
    let B = q.dim(0), T = q.dim(1), Hk = q.dim(2), Dk = q.dim(3)
    let Hv = v.dim(2), Dv = v.dim(3)

    var state = state ?? MLXArray.zeros([B, Hv, Dv, Dk], dtype: .float32)

    var q = q, k = k
    let repeatFactor = Hv / Hk
    if repeatFactor > 1 {
        q = repeated(q, count: repeatFactor, axis: -2)
        k = repeated(k, count: repeatFactor, axis: -2)
    }

    var ys: [MLXArray] = []
    ys.reserveCapacity(T)
    for t in 0..<T {
        let (y, newState) = gatedDeltaStep(
            q[0..., t, 0..., 0...],
            k[0..., t, 0..., 0...],
            v[0..., t, 0..., 0...],
            g[0..., t, 0...],
            beta[0..., t, 0...],
            state
        )
        ys.append(y)
        state = newState
    }
    return (stacked(ys, axis: 1), state)
}

/// GDP Householder update: expands q/g to the R-substep resolution and runs
/// the gated delta recurrence, returning the output at the last substep of
/// each token.
// MARK: - GDP Householder Metal Kernel

/// Fused GDP Householder recurrence. One kernel launch replaces the entire
/// sequential `gatedDeltaOps` loop: each SIMD group owns one (batch, v-head)
/// state slice, loops over tokens and householder substeps in-register, and
/// writes the per-token output plus the updated state.
///
/// Ported from the reference mlx-lm implementation
/// (`_make_gdp_householder_kernel` in the add-nemochonk branch).
///
/// Grid: (32, Dv, B * Hv) — x is the SIMD lane over Dk, y is the dv row,
/// z is the (batch, head) pair. Threadgroup: (32, 4, 1).
private let gdpHouseholderKernelSource = """
    auto n = thread_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    constexpr int n_per_t = Dk / 32;

    auto q_ = q_tok + b_idx * Ntok * Hk * Dk + hk_idx * Dk;
    auto k_ = k + b_idx * Ntok * R * Hk * Dk + hk_idx * Dk;
    auto v_ = v + b_idx * Ntok * R * Hv * Dv + hv_idx * Dv;
    auto g_ = g_tok + b_idx * Ntok * Hv;
    auto beta_ = beta + b_idx * Ntok * R * Hv;
    y += b_idx * Ntok * Hv * Dv + hv_idx * Dv;

    auto dk_idx = thread_position_in_threadgroup.x;
    auto dv_idx = thread_position_in_grid.y;

    auto i_state = state_in + (n * Dv + dv_idx) * Dk;
    auto o_state = state_out + (n * Dv + dv_idx) * Dk;

    float state[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
      state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
    }

    for (int tok = 0; tok < Ntok; ++tok) {
      float g_val = static_cast<float>(g_[hv_idx]);
      for (int i = 0; i < n_per_t; ++i) {
        state[i] = state[i] * g_val;
      }

      for (int r = 0; r < R; ++r) {
        float kv_mem = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          kv_mem += state[i] * static_cast<float>(k_[s_idx]);
        }
        kv_mem = simd_sum(kv_mem);

        float delta =
            (static_cast<float>(v_[dv_idx]) - kv_mem) *
            static_cast<float>(beta_[hv_idx]);

        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = state[i] + static_cast<float>(k_[s_idx]) * delta;
        }
        k_ += Hk * Dk;
        v_ += Hv * Dv;
        beta_ += Hv;
      }

      float out = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        out += state[i] * static_cast<float>(q_[s_idx]);
      }
      out = simd_sum(out);
      if (thread_index_in_simdgroup == 0) {
        y[dv_idx] = static_cast<InT>(out);
      }

      q_ += Hk * Dk;
      g_ += Hv;
      y += Hv * Dv;
    }

    for (int i = 0; i < n_per_t; ++i) {
      o_state[n_per_t * dk_idx + i] = static_cast<StT>(state[i]);
    }
"""

/// Cached kernel handle. MLX JIT-caches the compiled pipeline per
/// (name, template args, dtypes), so a single handle serves all calls.
private let gdpHouseholderKernel: MLXFast.MLXFastKernel? = {
    #if os(macOS) || os(iOS) || os(tvOS) || os(visionOS)
        return MLXFast.metalKernel(
            name: "nemochonk_gdp_householder",
            inputNames: ["q_tok", "k", "v", "g_tok", "beta", "state_in", "Ntok"],
            outputNames: ["y", "state_out"],
            source: gdpHouseholderKernelSource,
            ensureRowContiguous: true
        )
    #else
        return nil
    #endif
}()

///
/// q: [B, T, Hk, Dk]; k: [B, T*R, Hk, Dk]; v: [B, T*R, Hv, Dv];
/// g: [B, T, Hv]; beta: [B, T*R, Hv]; state: [B, Hv, Dv, Dk].
private func gdpHouseholderUpdate(
    _ qTok: MLXArray, _ k: MLXArray, _ v: MLXArray,
    _ gTok: MLXArray, _ beta: MLXArray, _ state: MLXArray?,
    numHouseholder R: Int
) -> (MLXArray, MLXArray) {
    let B = qTok.dim(0), T = qTok.dim(1), Hk = qTok.dim(2), Dk = qTok.dim(3)
    let Hv = v.dim(2), Dv = v.dim(3)

    // DIAGNOSTIC: Metal kernel disabled to isolate garbage output cause.
    // if let kernel = gdpHouseholderKernel, Dk >= 32, Dk % 32 == 0 {
    //     let stateIn = state ?? MLXArray.zeros([B, Hv, Dv, Dk], dtype: .float32)
    //     let results = kernel(
    //         [qTok, k, v, gTok, beta, stateIn, MLXArray(Int32(T))],
    //         template: [
    //             ("InT", qTok.dtype), ("StT", stateIn.dtype),
    //             ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("R", R),
    //         ],
    //         grid: (32, Dv, B * Hv),
    //         threadGroup: (32, 4, 1),
    //         outputShapes: [[B, T, Hv, Dv], [B, Hv, Dv, Dk]],
    //         outputDTypes: [qTok.dtype, stateIn.dtype]
    //     )
    //     return (results[0], results[1])
    // }

    if R == 1 {
        return gatedDeltaOps(qTok, k, v, gTok, beta, state)
    }

    // Pad q with R-1 zeros before each real q, and g with R-1 ones after
    // each real g, so the recurrence runs at T*R resolution and the real
    // output lands on the last substep of each token.
    let qZeros = MLXArray.zeros([B, T, R - 1, Hk, Dk], dtype: qTok.dtype)
    let qExp = concatenated([qZeros, qTok.expandedDimensions(axis: 2)], axis: 2)
        .reshaped(B, T * R, Hk, Dk)
    let gOnes = MLXArray.ones([B, T, R - 1, Hv], dtype: gTok.dtype)
    let gExp = concatenated([gTok.expandedDimensions(axis: 2), gOnes], axis: 2)
        .reshaped(B, T * R, Hv)

    let (yExp, newState) = gatedDeltaOps(qExp, k, v, gExp, beta, state)

    // Take the output at the last substep of each token.  yExp is
    // [B, T*R, Hv, Dv]; reshape to [B, T, R, Hv, Dv] and slice the last
    // substep.
    let y = yExp.reshaped(B, T, R, Hv, Dv)[0..., 0..., R - 1, 0..., 0...]
    return (y, newState)
}

// MARK: - Compiled Functions (kernel fusion via MLX compile)
//
// The Python reference wraps hot functions in `@mx.compile(shapeless=True)`,
// fusing 3-8 MLX ops into single GPU kernel launches. Swift MLX provides the
// same capability through `compile()`. These compiled closures are NemoChonk-
// scoped: they are only called from this file, and the original unfused
// implementations remain as fallbacks for non-Metal devices.
//
// Scalar parameters (eps, scales, flags) are captured as closure constants —
// they are baked into the traced graph, matching Python's `mx.compile` behavior.
// Config-driven values are passed through wrapper functions that create the
// compiled closure with the right constants.

/// Fused: `exp(-exp(A_log) * softplus(a + dt_bias))` — 5 ops → 1 kernel.
/// Called once per GDP layer (32x per token). All inputs are arrays.
private let compiledComputeG: (MLXArray, MLXArray, MLXArray) -> MLXArray = compile {
    aLog, a, dtBias in
    exp(-exp(aLog.asType(.float32)) * softplus(a + dtBias))
}

/// Fused indexer head sum: `relu(scores) * weights` summed over heads.
/// Called once per DSA layer during prefill (8x per token, T>1 only).
/// All inputs are arrays.
private let compiledHeadSum: (MLXArray, MLXArray) -> MLXArray = compile { scores, weights in
    (maximum(scores, MLXArray(0.0)) * weights).sum(axis: 1, keepDims: true)
}

/// Creates a fused wide-residual read: weighted sum over residual streams + RMSNorm.
/// Called ~60x per token (2x per MoE layer, 1x per layer, 1x final head).
/// `eps` is captured as a constant in the traced graph.
private func makeCompiledWideReadNorm(eps: Float) -> (MLXArray, MLXArray, MLXArray) -> MLXArray {
    compile { streams, readWeight, normWeight in
        let w = readWeight.asType(streams.dtype)[.newAxis, .newAxis, .ellipsis, .newAxis]
        let mixed = (streams * w).sum(axis: 2)
        return MLXFast.rmsNorm(mixed, weight: normWeight, eps: eps)
    }
}

/// Fused wide-residual write: `streams * retain + update.expand * write`.
/// Called 2x per layer (80x per token). All inputs are arrays.
private let compiledWideWrite: (MLXArray, MLXArray, MLXArray, MLXArray) -> MLXArray = compile {
    streams, update, retainWeight, writeWeight in
    let r = retainWeight.asType(streams.dtype)[.newAxis, .newAxis, .ellipsis, .newAxis]
    let w = writeWeight.asType(streams.dtype)[.newAxis, .newAxis, .ellipsis, .newAxis]
    return streams * r + update.expandedDimensions(axis: 2) * w
}

/// Creates a fused GDP output gate + norm: `silu(gate) * y`, per-head RMSNorm, o_norm scale.
/// Called once per GDP layer (32x per token).
/// `eps`, `numHeads`, `headDim` are captured as constants.
private func makeCompiledGdpGateNorm(eps: Float, numHeads: Int, headDim: Int) ->
    (MLXArray, MLXArray, MLXArray) -> MLXArray {
    compile { y, gate, oNorm in
        let B = y.dim(0), T = y.dim(1)
        var h = (y * silu(gate)).reshaped(B, T, numHeads, headDim)
        h = MLXFast.rmsNorm(h, weight: MLXArray.ones([headDim], dtype: h.dtype), eps: eps)
        return h.reshaped(B, T, numHeads * headDim) * oNorm
    }
}

/// Creates a fused router: sigmoid probabilities + load-balancing bias selection.
/// Called once per MoE layer (28x per token). Returns (probs, sel).
/// `biasOnLogits` is captured as a constant.
private func makeCompiledRouterProbsSel(biasOnLogits: Bool) ->
    (MLXArray, MLXArray) -> (MLXArray, MLXArray) {
    compile { logits, routerBiases in
        let lf = logits.asType(.float32)
        let probs = sigmoid(lf)
        let sel = (biasOnLogits ? lf : probs) + routerBiases.asType(.float32)
        return (probs, sel)
    }
}

/// Creates a fused router score normalization + scaling.
/// Called once per MoE layer (28x per token).
/// `routedScale` and `normWeights` are captured as constants.
private func makeCompiledRouterNormScale(routedScale: Float, normWeights: Bool, dtype: DType) ->
    (MLXArray) -> MLXArray {
    compile { scores in
        var s = scores
        if normWeights {
            s = s / (s.sum(axis: -1, keepDims: true) + 1e-20)
        }
        return (s * routedScale).asType(dtype)
    }
}

/// Creates a fused QK normalization for GDP: L2-normalize q/k, fold headDim^-0.5 into q.
/// Called once per GDP layer (32x per token).
/// `invScale` and `eps` are captured as constants.
private func makeCompiledNormalizeQK(invScale: Float, eps: Float) ->
    (MLXArray, MLXArray) -> (MLXArray, MLXArray) {
    compile { q, k in
        let rmsEps = eps * invScale * invScale
        let qNorm = (invScale * invScale) * MLXFast.rmsNorm(
            q, weight: MLXArray.ones([q.dim(-1)], dtype: q.dtype), eps: rmsEps)
        let kNorm = invScale * MLXFast.rmsNorm(
            k, weight: MLXArray.ones([k.dim(-1)], dtype: k.dtype), eps: rmsEps)
        return (qNorm, kNorm)
    }
}

// MARK: - Compiled function cache
//
// Compiled closures are traced on first call and cached by MLX. Creating them
// once per unique scalar configuration avoids re-tracing. The cache is
// thread-safe; compilation happens under MLX's eval lock internally.

private let compiledCacheLock = NSLock()
private var wideReadNormCache: [Float: (MLXArray, MLXArray, MLXArray) -> MLXArray] = [:]
private var gdpGateNormCache: [String: (MLXArray, MLXArray, MLXArray) -> MLXArray] = [:]
private var routerProbsSelCache: [Bool: (MLXArray, MLXArray) -> (MLXArray, MLXArray)] = [:]
private var routerNormScaleCache: [String: (MLXArray) -> MLXArray] = [:]
private var normalizeQKCache: [String: (MLXArray, MLXArray) -> (MLXArray, MLXArray)] = [:]

private func cachedWideReadNorm(eps: Float) -> (MLXArray, MLXArray, MLXArray) -> MLXArray {
    compiledCacheLock.lock()
    defer { compiledCacheLock.unlock() }
    if let fn = wideReadNormCache[eps] { return fn }
    let fn = makeCompiledWideReadNorm(eps: eps)
    wideReadNormCache[eps] = fn
    return fn
}

private func cachedGdpGateNorm(eps: Float, numHeads: Int, headDim: Int) ->
    (MLXArray, MLXArray, MLXArray) -> MLXArray {
    let key = "\(eps)/\(numHeads)/\(headDim)"
    compiledCacheLock.lock()
    defer { compiledCacheLock.unlock() }
    if let fn = gdpGateNormCache[key] { return fn }
    let fn = makeCompiledGdpGateNorm(eps: eps, numHeads: numHeads, headDim: headDim)
    gdpGateNormCache[key] = fn
    return fn
}

private func cachedRouterProbsSel(biasOnLogits: Bool) ->
    (MLXArray, MLXArray) -> (MLXArray, MLXArray) {
    compiledCacheLock.lock()
    defer { compiledCacheLock.unlock() }
    if let fn = routerProbsSelCache[biasOnLogits] { return fn }
    let fn = makeCompiledRouterProbsSel(biasOnLogits: biasOnLogits)
    routerProbsSelCache[biasOnLogits] = fn
    return fn
}

private func cachedRouterNormScale(routedScale: Float, normWeights: Bool, dtype: DType) ->
    (MLXArray) -> MLXArray {
    let key = "\(routedScale)/\(normWeights)/\(dtype)"
    compiledCacheLock.lock()
    defer { compiledCacheLock.unlock() }
    if let fn = routerNormScaleCache[key] { return fn }
    let fn = makeCompiledRouterNormScale(routedScale: routedScale, normWeights: normWeights, dtype: dtype)
    routerNormScaleCache[key] = fn
    return fn
}

private func cachedNormalizeQK(invScale: Float, eps: Float) ->
    (MLXArray, MLXArray) -> (MLXArray, MLXArray) {
    let key = "\(invScale)/\(eps)"
    compiledCacheLock.lock()
    defer { compiledCacheLock.unlock() }
    if let fn = normalizeQKCache[key] { return fn }
    let fn = makeCompiledNormalizeQK(invScale: invScale, eps: eps)
    normalizeQKCache[key] = fn
    return fn
}

// MARK: - GDP Attention

/// Gated DeltaProduct (GDP) linear attention with Householder updates.
final class GDPAttention: Module {
    let numHeads: Int
    let dk: Int
    let dv: Int
    let numHouseholder: Int
    let convKernelSize: Int
    let rmsNormEps: Float
    let decayLowerBound: Float?

    let dQ: Int
    let dK: Int
    let dV: Int
    let convDim: Int
    let vInner: Int

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_gate") var oGate: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "decay_proj") var decayProj: Linear
    @ModuleInfo(key: "beta_proj") var betaProj: Linear

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d

    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "o_norm") var oNorm: MLXArray

    init(_ args: NemoChonkConfiguration) {
        self.numHeads = args.gdpNQkHeads
        self.dk = args.gdpQkHeadDim
        self.dv = args.gdpVHeadDim
        self.numHouseholder = args.gdpNumHouseholder
        self.convKernelSize = args.gdpConvKernelSize
        self.rmsNormEps = args.rmsNormEps
        self.decayLowerBound = args.gdpDecayLowerBound

        self.dQ = numHeads * dk
        self.dK = numHeads * dk * numHouseholder
        self.dV = numHeads * dv * numHouseholder
        self.convDim = dQ + dK + dV
        self.vInner = numHeads * dv

        self._qProj.wrappedValue = Linear(args.hiddenSize, dQ, bias: false)
        self._kProj.wrappedValue = Linear(args.hiddenSize, dK, bias: false)
        self._vProj.wrappedValue = Linear(args.hiddenSize, dV, bias: false)
        self._oGate.wrappedValue = Linear(args.hiddenSize, vInner, bias: false)
        self._oProj.wrappedValue = Linear(vInner, args.hiddenSize, bias: false)
        self._decayProj.wrappedValue = Linear(args.hiddenSize, numHeads, bias: false)
        self._betaProj.wrappedValue = Linear(args.hiddenSize, numHeads * numHouseholder, bias: false)

        self._conv1d.wrappedValue = Conv1d(
            inputChannels: convDim, outputChannels: convDim,
            kernelSize: convKernelSize, groups: convDim, bias: false)

        self._aLog.wrappedValue = MLXArray.zeros([numHeads], dtype: .float32)
        self._dtBias.wrappedValue = MLXArray.zeros([numHeads], dtype: .float32)
        self._oNorm.wrappedValue = MLXArray.ones([vInner], dtype: .bfloat16)

        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: MambaCache?) -> MLXArray {
        let B = x.dim(0), T = x.dim(1)
        let H = numHeads, Dk = dk, Dv = dv, R = numHouseholder

        var qkv = concatenated([qProj(x), kProj(x), vProj(x)], axis: -1)

        // Causal depthwise conv1d with state cache.
        var convState = cache?[0]
        if convState == nil {
            convState = MLXArray.zeros([B, convKernelSize - 1, convDim], dtype: qkv.dtype)
        }
        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, MLXArray(0))
        }
        let convIn = concatenated([convState!, qkv], axis: 1)
        if let cache {
            let keep = convKernelSize - 1
            cache[0] = convIn[0..., (convIn.dim(1) - keep)..<convIn.dim(1), 0...]
        }

        let mixed = silu(conv1d(convIn))

        // Split into q, k, v.  q has 1 substep per token; k/v have R.
        let qRaw = mixed[0..., 0..., 0..<dQ].reshaped(B, T, 1, H, Dk)
        let kRaw = mixed[0..., 0..., dQ..<(dQ + dK)].reshaped(B, T, R, H, Dk)
        let vRaw = mixed[0..., 0..., (dQ + dK)..<convDim].reshaped(B, T, R, H, Dv)

        let (qNorm, kNorm) = normalizeQK(
            qRaw, kRaw, invScale: Float(1.0 / sqrt(Double(Dk))), eps: 1e-6)
        let qTok = qNorm.reshaped(B, T, H, Dk)
        let kExp = kNorm.reshaped(B, T * R, H, Dk)
        let vExp = vRaw.reshaped(B, T * R, H, Dv)

        // Decay gate and beta.
        var gTok = computeG(aLog, decayProj(x), dtBias)
        if let lowerBound = decayLowerBound {
            gTok = clip(gTok, min: MLXArray(exp(lowerBound)), max: MLXArray(1.0))
        }
        var betaExp = sigmoid(betaProj(x).asType(.float32)).reshaped(B, T * R, H)

        if let mask {
            gTok = MLX.where(mask[.ellipsis, .newAxis], gTok, MLXArray(1.0))
            let maskExp = repeated(mask, count: R, axis: 1)[.ellipsis, .newAxis]
            betaExp = MLX.where(maskExp, betaExp, MLXArray(0.0))
        }

        var state = cache?[1]
        if state == nil {
            state = MLXArray.zeros([B, H, Dv, Dk], dtype: .float32)
        }

        let (yTok, newState) = gdpHouseholderUpdate(
            qTok, kExp, vExp,
            gTok.asType(qTok.dtype), betaExp.asType(qTok.dtype),
            state, numHouseholder: R)

        if let cache {
            cache[1] = newState
        }

        // Gated group RMSNorm: silu(gate) * y, per-head RMSNorm, then o_norm.
        let y = yTok.reshaped(B, T, vInner)
        let gate = oGate(x)
        var h = (y * silu(gate)).reshaped(B, T, H, Dv)
        h = MLXFast.rmsNorm(h, weight: MLXArray.ones([Dv], dtype: h.dtype), eps: rmsNormEps)
        h = h.reshaped(B, T, vInner) * oNorm

        return oProj(h)
    }
}

// MARK: - Lightning Indexer

/// DSA Lightning Indexer: computes top-k key indices for sparse attention.
final class LightningIndexer: Module {
    let nHeads: Int
    let headDim: Int
    let topk: Int
    let weightScale: Float

    @ModuleInfo(key: "q_input_norm") var qInputNorm: LayerNorm
    @ModuleInfo(key: "wq_b") var wqB: Linear
    @ModuleInfo(key: "wk") var wk: Linear
    @ModuleInfo(key: "k_norm") var kNorm: LayerNorm
    @ModuleInfo(key: "weights_proj") var weightsProj: Linear

    init(_ args: NemoChonkConfiguration) {
        self.nHeads = args.dsaNHeads
        self.headDim = args.dsaHeadDim
        self.topk = args.dsaTopk
        self.weightScale = Float(pow(Double(headDim * nHeads), -0.5))

        self._qInputNorm.wrappedValue = LayerNorm(dimensions: args.hiddenSize, eps: args.dsaNormEps)
        self._wqB.wrappedValue = Linear(args.hiddenSize, nHeads * headDim, bias: false)
        self._wk.wrappedValue = Linear(args.hiddenSize, headDim, bias: false)
        self._kNorm.wrappedValue = LayerNorm(dimensions: headDim, eps: args.dsaNormEps)
        self._weightsProj.wrappedValue = Linear(args.hiddenSize, nHeads, bias: false)

        super.init()
    }

    /// Returns top-k indices [B, 1, T, topk], or nil when the cache is shorter
    /// than topk (dense attention is used instead).
    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: (any KVCache)?) -> MLXArray? {
        let B = x.dim(0), T = x.dim(1)

        var k = kNorm(wk(x)).reshaped(B, 1, T, headDim)
        if let cache {
            (k, _) = cache.update(keys: k, values: k)
        }
        if k.dim(2) <= topk {
            return nil
        }

        let q = wqB(qInputNorm(x)).reshaped(B, T, nHeads, headDim).transposed(0, 2, 1, 3)
        var scores = q.asType(.float32).matmul(k.asType(.float32).transposed(0, 1, 3, 2))
        let weights = (weightsProj(x).asType(.float32) * weightScale)
            .transposed(0, 2, 1)[.ellipsis, .newAxis]

        // Sum over heads: relu(scores) * weights, summed over the head axis.
        scores = (maximum(scores, MLXArray(0.0)) * weights).sum(axis: 1, keepDims: true)

        if let mask {
            scores = MLX.where(mask, scores, MLXArray(-Float.infinity))
        }

        return argPartition(scores, kth: -topk, axis: -1)[.ellipsis, (-topk)...]
    }
}

// MARK: - DSA Attention

/// DeepSeek-style Sparse Attention: MQA with a Lightning Indexer for top-k
/// key selection. NoPE (no rotary embeddings).
final class DSAAttention: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "indexer") var indexer: LightningIndexer

    init(_ args: NemoChonkConfiguration) {
        self.numHeads = args.numAttentionHeads
        self.numKVHeads = args.numKeyValueHeads
        self.headDim = args.headDim
        self.scale = Float(pow(Double(headDim), -0.5))

        self._qProj.wrappedValue = Linear(args.hiddenSize, numHeads * headDim, bias: false)
        self._kProj.wrappedValue = Linear(args.hiddenSize, numKVHeads * headDim, bias: false)
        self._vProj.wrappedValue = Linear(args.hiddenSize, numKVHeads * headDim, bias: false)
        self._oProj.wrappedValue = Linear(numHeads * headDim, args.hiddenSize, bias: false)
        self._indexer.wrappedValue = LightningIndexer(args)

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: CacheList?
    ) -> MLXArray {
        let B = x.dim(0), T = x.dim(1)
        // Cast to `any KVCache` (not KVCacheSimple) so BatchKVCache children
        // work when the parallel engine batches this layer across rows.
        let kvCache = cache?[0] as? any KVCache
        let idxCache = cache?[1] as? any KVCache

        let q = qProj(x).reshaped(B, T, numHeads, headDim).transposed(0, 2, 1, 3)
        var k = kProj(x).reshaped(B, T, numKVHeads, headDim).transposed(0, 2, 1, 3)
        var v = vProj(x).reshaped(B, T, numKVHeads, headDim).transposed(0, 2, 1, 3)

        if let kvCache {
            (k, v) = kvCache.update(keys: k, values: v)
        }

        // Convert mask to array form for the indexer.
        let maskArray: MLXArray?
        if case .array(let m) = mask {
            maskArray = m
        } else {
            maskArray = nil
        }

        let topkIndices = indexer(x, mask: maskArray, cache: idxCache)

        let out: MLXArray
        if topkIndices == nil {
            out = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: mask)
        } else if T == 1 {
            // Decode: gather the selected keys/values.
            let idx = topkIndices![0..., 0..., 0, 0...]
            let kSel = takeAlong(k, idx[.ellipsis, .newAxis], axis: 2)
            let vSel = takeAlong(v, idx[.ellipsis, .newAxis], axis: 2)
            out = MLXFast.scaledDotProductAttention(
                queries: q, keys: kSel, values: vSel, scale: scale, mask: .none)
        } else {
            // Prefill: build a sparse mask that only attends to selected keys.
            let S = k.dim(2)
            var selMask = MLXArray.full(
                [B, 1, T, S], values: MLXArray(-Float.infinity), dtype: q.dtype)
            selMask = putAlong(
                selMask, topkIndices!,
                values: MLXArray.zeros(topkIndices!.shape, dtype: q.dtype), axis: -1)
            if let maskArray {
                selMask = MLX.where(maskArray, selMask, MLXArray(-Float.infinity))
            }
            out = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: .array(selMask))
        }

        return oProj(out.transposed(0, 2, 1, 3).reshaped(B, T, numHeads * headDim))
    }
}

// MARK: - Dense FFN

/// Non-gated MLP with clamped squared-ReLU activation.
final class DenseFFN: Module, UnaryLayer {
    let clampLimit: Float

    @ModuleInfo(key: "w1") var w1: Linear
    @ModuleInfo(key: "w2") var w2: Linear

    init(_ args: NemoChonkConfiguration) {
        self.clampLimit = args.squaredReluTanhClampScale
        self._w1.wrappedValue = Linear(args.hiddenSize, args.intermediateSize, bias: false)
        self._w2.wrappedValue = Linear(args.intermediateSize, args.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(clampedSquaredRelu(w1(x), limit: clampLimit))
    }
}

// MARK: - Shared Expert FFN

/// Shared expert: a dense FFN with clamped squared-ReLU, sized at
/// `moeExpertHiddenDim * numSharedExperts`.
final class SharedFFN: Module, UnaryLayer {
    let clampLimit: Float

    @ModuleInfo(key: "w1") var w1: Linear
    @ModuleInfo(key: "w2") var w2: Linear

    init(_ args: NemoChonkConfiguration) {
        self.clampLimit = args.squaredReluTanhClampScale
        let hidden = args.moeExpertHiddenDim * args.moeNumSharedExperts
        self._w1.wrappedValue = Linear(args.hiddenSize, hidden, bias: false)
        self._w2.wrappedValue = Linear(hidden, args.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(clampedSquaredRelu(w1(x), limit: clampLimit))
    }
}

// MARK: - Switch Squared ReLU MLP

/// Batched routed experts (w1 -> clamped squared ReLU -> w2) using
/// SwitchLinear.  When the checkpoint stores MXFP4-quantized experts, the
/// loader converts these to QuantizedSwitchLinear.
final class SwitchSquaredReluMLP: Module {
    let clampLimit: Float

    @ModuleInfo(key: "w1") var w1: SwitchLinear
    @ModuleInfo(key: "w2") var w2: SwitchLinear

    init(inputDims: Int, hiddenDims: Int, numExperts: Int, clampLimit: Float) {
        self.clampLimit = clampLimit
        self._w1.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: false)
        self._w2.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var x = expandedDimensions(x, axes: [-2, -3])
        let doSort = indices.size >= 64
        var idx = indices
        var invOrder = MLXArray()

        if doSort {
            (x, idx, invOrder) = gatherSort(x: x, indices: indices)
        }

        x = w1(x, idx, sortedIndices: doSort)
        x = clampedSquaredRelu(x, limit: clampLimit)
        x = w2(x, idx, sortedIndices: doSort)

        if doSort {
            x = scatterUnsort(x: x, invOrder: invOrder, shape: indices.shape)
        }
        return x.squeezed(axis: -2)
    }
}

// MARK: - Latent MoE

/// Shortcut Latent MoE: the routed branch reads the pre-mixer residual
/// (shortcut), projects to a latent space, runs the routed experts there,
/// and projects back.  The shared expert reads the post-mixer FFN input.
final class LatentMoE: Module {
    let numExperts: Int
    let topK: Int
    let routedScale: Float
    let normWeights: Bool
    let biasOnLogits: Bool
    let useLoadBalancingBias: Bool

    @ModuleInfo(key: "gate") var gate: Linear
    @ParameterInfo(key: "router_biases") var routerBiases: MLXArray

    @ModuleInfo(key: "routed_expert_down_proj") var routedExpertDownProj: Linear
    @ModuleInfo(key: "routed_expert_up_proj") var routedExpertUpProj: Linear
    @ModuleInfo(key: "routed_expert_norm") var routedExpertNorm: RMSNorm
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchSquaredReluMLP
    @ModuleInfo(key: "shared_experts") var sharedExperts: SharedFFN

    init(_ args: NemoChonkConfiguration) {
        self.numExperts = args.moeNumExperts
        self.topK = args.moeNumExpertsPerTok
        self.routedScale = args.moeRoutedScale
        self.normWeights = args.moeRenormStrategy == "NORMALIZED_SIGMOID"
        self.biasOnLogits = args.moeRouterBiasSpace == "logit"
        self.useLoadBalancingBias = args.moeUseLoadBalancingBias

        self._gate.wrappedValue = Linear(args.hiddenSize, numExperts, bias: false)
        self._routerBiases.wrappedValue = MLXArray.zeros([numExperts], dtype: .float32)

        self._routedExpertDownProj.wrappedValue = Linear(
            args.hiddenSize, args.moeExpertLatentDim, bias: false)
        self._routedExpertUpProj.wrappedValue = Linear(
            args.moeExpertLatentDim, args.hiddenSize, bias: false)
        self._routedExpertNorm.wrappedValue = RMSNorm(
            dimensions: args.moeExpertLatentDim, eps: args.rmsNormEps)
        self._switchMLP.wrappedValue = SwitchSquaredReluMLP(
            inputDims: args.moeExpertLatentDim,
            hiddenDims: args.moeExpertHiddenDim,
            numExperts: numExperts,
            clampLimit: args.squaredReluTanhClampScale)
        self._sharedExperts.wrappedValue = SharedFFN(args)

        super.init()
    }

    func callAsFunction(_ xShared: MLXArray, _ xShortcut: MLXArray) -> MLXArray {
        let sharedOut = sharedExperts(xShared)

        // Router: sigmoid scores, optional load-balancing bias, top-k selection.
        let logits = gate(xShortcut).asType(.float32)
        let probs = sigmoid(logits)
        let sel: MLXArray
        if useLoadBalancingBias {
            sel = (biasOnLogits ? logits : probs) + routerBiases.asType(.float32)
        } else {
            sel = probs
        }

        let inds = argPartition(-sel, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        var scores = takeAlong(probs, inds, axis: -1)
        if normWeights {
            scores = scores / (scores.sum(axis: -1, keepDims: true) + 1e-20)
        }
        scores = (scores * routedScale).asType(xShortcut.dtype)

        // Routed branch: project to latent, run experts, weight-sum, project back.
        let latent = routedExpertDownProj(xShortcut)
        var routedLat = switchMLP(latent, inds)
        routedLat = (routedLat * scores[.ellipsis, .newAxis]).sum(axis: -2)
        routedLat = routedExpertNorm(routedLat)

        return sharedOut + routedExpertUpProj(routedLat)
    }
}

// MARK: - Decoder Layer

/// One NemoChonk decoder block: mixer (GDP or DSA) + optional FFN (dense or
/// MoE), connected through 3-stream wide residuals.
final class NemoChonkDecoderLayer: Module {
    let blockSpec: String
    let isLinear: Bool
    let hasDenseFFN: Bool
    let hasMoEFFN: Bool

    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "attn_conn") var attnConn: WideResidualConnection

    @ModuleInfo(key: "linear_attn") var linearAttn: GDPAttention?
    @ModuleInfo(key: "self_attn") var selfAttn: DSAAttention?

    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm?
    @ModuleInfo(key: "ffn_conn") var ffnConn: WideResidualConnection?

    @ParameterInfo(key: "shortcut_read_weight") var shortcutReadWeight: MLXArray?
    @ModuleInfo(key: "shortcut_pre_norm") var shortcutPreNorm: RMSNorm?

    @ModuleInfo(key: "mlp") var mlp: Module?

    init(_ args: NemoChonkConfiguration, blockSpec: String) {
        self.blockSpec = blockSpec
        self.isLinear = NemoChonkConfiguration.isLinear(blockSpec)
        self.hasDenseFFN = NemoChonkConfiguration.hasDense(blockSpec)
        self.hasMoEFFN = NemoChonkConfiguration.hasMoE(blockSpec)

        self._inputLayernorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._attnConn.wrappedValue = WideResidualConnection(numResiduals: args.numResiduals)

        if isLinear {
            self._linearAttn.wrappedValue = GDPAttention(args)
        } else {
            self._selfAttn.wrappedValue = DSAAttention(args)
        }

        if hasDenseFFN || hasMoEFFN {
            self._postAttentionLayernorm.wrappedValue = RMSNorm(
                dimensions: args.hiddenSize, eps: args.rmsNormEps)
            self._ffnConn.wrappedValue = WideResidualConnection(numResiduals: args.numResiduals)
        }

        if hasMoEFFN {
            self._shortcutReadWeight.wrappedValue =
                MLXArray.ones([args.numResiduals], dtype: .float32) / Float(args.numResiduals)
            self._shortcutPreNorm.wrappedValue = RMSNorm(
                dimensions: args.hiddenSize, eps: args.rmsNormEps)
            self._mlp.wrappedValue = LatentMoE(args)
        } else if hasDenseFFN {
            self._mlp.wrappedValue = DenseFFN(args)
        }

        super.init()
    }

    func callAsFunction(
        _ streams: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?, cache: KVCache?
    ) -> MLXArray {
        var streams = streams

        let cur = attnConn.read(streams, norm: inputLayernorm)

        var shortcut: MLXArray?
        if hasMoEFFN, let shortcutPreNorm, let shortcutReadWeight {
            shortcut = wideReadNorm(
                streams, readWeight: shortcutReadWeight,
                normWeight: shortcutPreNorm.weight, eps: shortcutPreNorm.eps)
        }

        let attnOut: MLXArray
        if isLinear, let linearAttn {
            attnOut = linearAttn(cur, mask: ssmMask, cache: cache as? MambaCache)
        } else if let selfAttn {
            attnOut = selfAttn(cur, mask: mask, cache: cache as? CacheList)
        } else {
            fatalError("NemoChonkDecoderLayer has no mixer")
        }
        streams = attnConn.write(streams, update: attnOut)

        if hasMoEFFN, let ffnConn, let postAttentionLayernorm, let mlp = mlp as? LatentMoE {
            let ffnIn = ffnConn.read(streams, norm: postAttentionLayernorm)
            streams = ffnConn.write(streams, update: mlp(ffnIn, shortcut!))
        } else if hasDenseFFN, let ffnConn, let postAttentionLayernorm, let mlp = mlp as? DenseFFN {
            let ffnIn = ffnConn.read(streams, norm: postAttentionLayernorm)
            streams = ffnConn.write(streams, update: mlp(ffnIn))
        }

        return streams
    }
}

// MARK: - Model Inner

public final class NemoChonkModelInner: Module {
    let args: NemoChonkConfiguration
    let vocabularySize: Int
    let numResiduals: Int

    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding

    let layers: [NemoChonkDecoderLayer]

    @ParameterInfo(key: "head_read_weight") var headReadWeight: MLXArray
    @ModuleInfo(key: "norm") var norm: RMSNorm

    let faIdx: Int?
    let ssmIdx: Int?

    public init(_ args: NemoChonkConfiguration) {
        self.args = args
        self.vocabularySize = args.vocabSize
        self.numResiduals = args.numResiduals

        precondition(args.vocabSize > 0)

        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabSize, dimensions: args.hiddenSize)

        self.layers = args.blocks.map { NemoChonkDecoderLayer(args, blockSpec: $0) }

        self._headReadWeight.wrappedValue =
            MLXArray.ones([args.numResiduals], dtype: .float32) / Float(args.numResiduals)
        self._norm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)

        self.faIdx = layers.firstIndex { !$0.isLinear }
        self.ssmIdx = layers.firstIndex { $0.isLinear }

        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?, inputsEmbeds: MLXArray? = nil) -> MLXArray {
        let h = inputsEmbeds ?? embedTokens(inputs)
        let B = h.dim(0), T = h.dim(1), D = h.dim(2)

        let faCache = faIdx.flatMap { cache?[$0] }
        // DSA layers wrap their KV cache in a CacheList; the attention mask
        // comes from the first child (the KV cache), which may be a
        // BatchKVCache when the parallel engine batches rows together.
        let faMaskCache: (any KVCache)? = {
            if let list = faCache as? CacheList { return list[0] }
            return faCache
        }()
        let faMask = createAttentionMask(h: h, cache: faMaskCache)
        let ssmMask = ssmIdx.flatMap { idx in
            createSSMMask(h: h, cache: cache?[idx] as? MambaCache)
        }

        // Broadcast the embedding to all residual streams.
        let hExpanded = h.expandedDimensions(axis: 2)
        var streams = broadcast(hExpanded, to: [B, T, numResiduals, D])

        for (i, layer) in layers.enumerated() {
            streams = layer(
                streams,
                mask: layer.isLinear ? .none : faMask,
                ssmMask: ssmMask,
                cache: cache?[i])
        }

        return wideReadNorm(
            streams, readWeight: headReadWeight,
            normWeight: norm.weight, eps: norm.eps)
    }
}

// MARK: - Model

/// NemoChonk (Mistral 5 Nano) language model.
public final class NemoChonkModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]

    public let model: NemoChonkModelInner
    public let args: NemoChonkConfiguration
    /// Raw config.json data, retained for the weight remapping adapter.
    /// Foreign-layout checkpoints (e.g. mistral_large5) carry per-tensor
    /// quantization overrides that the adapter needs to dequantize correctly.
    public let configurationData: Data?

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public var capabilities: LMModelCapabilities {
        var caps: LMModelCapabilities = []
        if self is any BlockDiffusionLanguageModel {
            caps.insert(.blockDiffusion)
        }
        return caps
    }

    public init(_ args: NemoChonkConfiguration) {
        self.args = args
        self.configurationData = nil
        self.vocabularySize = args.vocabSize
        self.kvHeads = args.blocks.map { block in
            NemoChonkConfiguration.isLinear(block) ? args.gdpNVHeads : args.numKeyValueHeads
        }
        self.model = NemoChonkModelInner(args)

        if !args.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabSize, bias: false)
        }

        super.init()
    }

    /// Designated init that also retains the raw config.json data for the
    /// weight remapping adapter. Used by the factory for model types whose
    /// checkpoints may arrive in a foreign tensor layout.
    public init(_ args: NemoChonkConfiguration, configurationData: Data) {
        self.args = args
        self.configurationData = configurationData
        self.vocabularySize = args.vocabSize
        self.kvHeads = args.blocks.map { block in
            NemoChonkConfiguration.isLinear(block) ? args.gdpNVHeads : args.numKeyValueHeads
        }
        self.model = NemoChonkModelInner(args)

        if !args.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabSize, bias: false)
        }

        super.init()
    }

    /// Apply the weight remapping adapter before sanitize when the checkpoint
    /// arrives in a foreign layout (detected by `language_model.` prefixes or
    /// fused projection names like `wqkv_gate`). Reference-layout checkpoints
    /// pass through unchanged. Quantized weights stay quantized — only fused
    /// projections are split, by slicing packed tensors along the row axis.
    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint

        // Detect foreign layout: presence of `language_model.` prefix on any key.
        let hasForeignPrefix = checkpoint.weights.keys.contains { $0.hasPrefix("language_model.") }
        let hasFusedProjections = checkpoint.weights.keys.contains {
            $0.contains("wqkv_gate") || $0.contains("w_decay_beta") || $0.contains("qkv_proj")
        }

        if hasForeignPrefix || hasFusedProjections, let configData = configurationData {
            let adapter = try NemoChonkWeightAdapter(configData: configData, args: args)
            checkpoint.weights = adapter.remap(checkpoint.weights)
            if let perLayer = checkpoint.perLayerQuantization {
                checkpoint.perLayerQuantization = adapter.remapPerLayerQuantization(perLayer)
            }
        }

        checkpoint.weights = try sanitize(
            weights: checkpoint.weights, metadata: checkpoint.metadata)
        return checkpoint
    }

    /// Protocol-required entry point. Delegates to the inputsEmbeds variant.
    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        callAsFunction(inputs, cache: cache, inputsEmbeds: nil)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?, inputsEmbeds: MLXArray?) -> MLXArray {
        let out = model(inputs, cache: cache, inputsEmbeds: inputsEmbeds)
        if let lmHead {
            var logits = lmHead(out)
            if args.unembLogitsInFp32 {
                logits = logits.asType(.float32)
            }
            return logits
        } else {
            var logits = model.embedTokens.asLinear(out)
            if args.unembLogitsInFp32 {
                logits = logits.asType(.float32)
            }
            return logits
        }
    }

    /// Create per-layer caches: MambaCache for GDP layers, CacheList of two
    /// KVCacheSimple (KV + indexer) for DSA layers. The parallel engine
    /// wraps DSA children in BatchKVCache for multi-row batching.
    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        args.blocks.map { block in
            if NemoChonkConfiguration.isLinear(block) {
                return MambaCache() as KVCache
            } else {
                return CacheList(KVCacheSimple(), KVCacheSimple()) as KVCache
            }
        }
    }

    /// The checkpoint stores weights already in MLX module format
    /// (model.layers.N.linear_attn.*, model.layers.N.mlp.switch_mlp.*, etc.).
    /// Sanitize filters out MTP/vision weights and handles tied embeddings.
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized = weights.filter { key, _ in
            !key.hasPrefix("mtp.")
                && !key.hasPrefix("mtp_")
                && !key.hasPrefix("vision_encoder.")
                && !key.hasPrefix("patch_merger.")
                && !key.hasPrefix("pre_mm_projector_norm.")
                && !key.hasPrefix("vision_language_adapter.")
                && !key.hasSuffix(".qscale_weight")
        }

        sanitized = filterLMHeadWeights(
            from: sanitized, tiedWordEmbeddings: args.tieWordEmbeddings)

        // Convert router_biases, A_log, dt_bias to float32.
        for (key, value) in sanitized {
            if key.hasSuffix("router_biases") || key.hasSuffix("A_log") || key.hasSuffix("dt_bias") {
                if value.dtype != .float32 {
                    sanitized[key] = value.asType(.float32)
                }
            }
        }

        return sanitized
    }

    public var loraLayers: [Module] {
        model.layers
    }
}

// MARK: - Chat conventions

extension NemoChonkModel {
    public var toolCallFormat: ToolCallFormat? { .mistral }
}
