//
//  NemoChonkWeightAdapter.swift
//  Frigate
//
//  Weight remapping adapter for NemoChonk-family checkpoints whose tensor
//  layout differs from the rao-studios reference (e.g. dsif2012's
//  mistral_large5 uncensored variants). Handles:
//
//  - Prefix stripping: `language_model.model.` → `model.`, `language_model.` → ``
//  - Key renaming: `self_attn` → `linear_attn` (GDP), `read_logit` → `read_weight`, etc.
//  - Fused projection splitting: `wqkv_gate` → q/k/v/o_gate, `w_decay_beta` → decay/beta,
//    `qkv_proj` → q/k/v (DSA). Quantized triplets (packed weight + scales + biases)
//    are split along dim 0 without dequantizing, preserving the original precision.
//  - Per-layer quantization remapping: config.json `quantization` keys are remapped
//    to match the new module paths so `quantize(model:)` resolves the right params.
//  - Filtering: vision tower, projector, MTP weights dropped (handled separately)
//
//  The adapter is purely functional: it takes raw checkpoint weights and the
//  model configuration, and returns weights in the layout NemoChonkModel expects.
//  Quantized weights stay quantized — only fused projections are split, by
//  slicing packed tensors along the row axis.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Remaps checkpoint weights from foreign NemoChonk-family layouts to the
/// rao-studios reference layout that `NemoChonkModel` expects.
///
/// Detection is driven by what's present in the weight keys, not by a
/// hardcoded model type: if `language_model.` prefixes or fused projections
/// (`wqkv_gate`, `qkv_proj`, `w_decay_beta`) are detected, the corresponding
/// transforms are applied. Checkpoints already in the reference layout pass
/// through unchanged.
public struct NemoChonkWeightAdapter: Sendable {
    let args: NemoChonkConfiguration

    public init(configData: Data, args: NemoChonkConfiguration) throws {
        self.args = args
    }

    // MARK: - Main entry point

    /// Remap raw checkpoint weights to the reference layout. Quantized
    /// triplets (`.weight` + `.scales` + `.biases`) pass through unchanged
    /// except for fused projections, which are split along dim 0.
    public func remap(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        // Pass 1: identify fused projection base keys that need splitting.
        // A fused base has a `.weight` key matching a fused pattern.
        var fusedBases: [String: FusedSpec] = [:]
        for key in weights.keys {
            guard key.hasSuffix(".weight") else { continue }
            let base = String(key.dropLast(".weight".count))
            let stripped = stripPrefix(base)
            if let spec = fusedSpec(for: stripped) {
                fusedBases[base] = spec
            }
        }

        // Pass 2: build result. Each key (`.weight`, `.scales`, `.biases`)
        // is processed independently — fused triplets are split per-key.
        var result: [String: MLXArray] = [:]

        for (key, value) in weights {
            if shouldFilter(key) { continue }

            // Check if this key belongs to a fused projection triplet.
            if let (fusedBase, spec) = fusedBases.first(where: { key.hasPrefix($0.key + ".") }) {
                let suffix = String(key.dropFirst(fusedBase.count))  // ".weight", ".scales", ".biases"
                let strippedBase = stripPrefix(fusedBase)

                // Split this tensor along dim 0 according to the spec.
                let parts = spec.splits(value)
                for (partName, partValue) in parts {
                    let newBase = strippedBase.replacingOccurrences(
                        of: spec.fusedName, with: spec.replacementBase)
                    result[newBase + "." + partName + suffix] = partValue
                }
                continue
            }

            // Non-fused key: strip prefix, rename, and transform values.
            let stripped = stripPrefix(key)
            let renamed = renameKey(stripped)
            result[renamed] = transformValue(stripped, value)
        }

        return result
    }

    /// Remap the per-layer quantization dictionary keys to match the new
    /// module paths. The config.json `quantization` section uses foreign
    /// key names (e.g. `language_model.model.layers.0.self_attn.o_proj`);
    /// after remapping, the model's paths are different (e.g.
    /// `model.layers.0.linear_attn.o_proj`).
    public func remapPerLayerQuantization(
        _ perLayer: BaseConfiguration.PerLayerQuantization
    ) -> BaseConfiguration.PerLayerQuantization {
        var remapped: [String: BaseConfiguration.QuantizationOption] = [:]

        for (key, option) in perLayer.perLayerQuantization {
            let stripped = stripPrefix(key)

            // Check if this is a fused projection base.
            if let spec = fusedSpec(for: stripped) {
                let newBase = stripped.replacingOccurrences(
                    of: spec.fusedName, with: spec.replacementBase)
                for partName in spec.partNames {
                    remapped[newBase + "." + partName] = option
                }
                continue
            }

            let renamed = renameKey(stripped)
            remapped[renamed] = option
        }

        return BaseConfiguration.PerLayerQuantization(
            quantization: perLayer.quantization,
            perLayerQuantization: remapped
        )
    }

    // MARK: - Filtering

    private func shouldFilter(_ key: String) -> Bool {
        if key.contains("vision_tower.") || key.contains("vision_encoder.") { return true }
        if key.contains("multi_modal_projector.") || key.contains("mm_projector.") { return true }
        if key.contains("patch_merger.") || key.contains("pre_mm_projector") { return true }
        if key.contains(".mtp.") || key.hasPrefix("mtp.") || key.contains("mtp.layers.") { return true }
        if key.hasSuffix(".qscale_weight") || key.hasSuffix(".qscale_bias") { return true }
        return false
    }

    // MARK: - Prefix stripping

    private func stripPrefix(_ key: String) -> String {
        var k = key
        if k.hasPrefix("language_model.model.") {
            k = String(k.dropFirst("language_model.".count))
        } else if k.hasPrefix("language_model.") {
            k = String(k.dropFirst("language_model.".count))
        }
        return k
    }

    // MARK: - Fused projection specs

    /// Describes how a fused projection splits into component parts.
    struct FusedSpec {
        /// The fused module name in the foreign layout (e.g. "self_attn.wqkv_gate").
        let fusedName: String
        /// What to replace the fused name with (e.g. "linear_attn").
        let replacementBase: String
        /// Component part names in order (e.g. ["q_proj", "k_proj", "v_proj", "o_gate"]).
        let partNames: [String]
        /// Row dimension of each part.
        let partDims: [Int]

        var partNamesWithDims: [(String, Int)] {
            Array(zip(partNames, partDims))
        }

        /// Split a tensor along dim 0 into parts. Returns (partName, slice) pairs.
        func splits(_ value: MLXArray) -> [(String, MLXArray)] {
            var offset = 0
            var result: [(String, MLXArray)] = []
            for (name, dim) in partNamesWithDims {
                result.append((name, value[offset..<(offset + dim), 0...]))
                offset += dim
            }
            return result
        }
    }

    /// Returns the fused spec for a stripped base key, or nil if not fused.
    private func fusedSpec(for strippedBase: String) -> FusedSpec? {
        let H = args.gdpNQkHeads
        let Dk = args.gdpQkHeadDim
        let Dv = args.gdpVHeadDim
        let R = args.gdpNumHouseholder

        if strippedBase.contains("self_attn.wqkv_gate") {
            return FusedSpec(
                fusedName: "self_attn.wqkv_gate",
                replacementBase: "linear_attn",
                partNames: ["q_proj", "k_proj", "v_proj", "o_gate"],
                partDims: [H * Dk, H * Dk * R, H * Dv * R, H * Dv]
            )
        }

        if strippedBase.contains("self_attn.w_decay_beta") {
            return FusedSpec(
                fusedName: "self_attn.w_decay_beta",
                replacementBase: "linear_attn",
                partNames: ["decay_proj", "beta_proj"],
                partDims: [H, H * R]
            )
        }

        if strippedBase.contains("self_attn.qkv_proj") {
            let numHeads = args.numAttentionHeads
            let numKVHeads = args.numKeyValueHeads
            let headDim = args.headDim
            return FusedSpec(
                fusedName: "self_attn.qkv_proj",
                replacementBase: "self_attn",
                partNames: ["q_proj", "k_proj", "v_proj"],
                partDims: [numHeads * headDim, numKVHeads * headDim, numKVHeads * headDim]
            )
        }

        return nil
    }

    // MARK: - Value transformations

    /// Apply activation functions to wide-residual logit parameters.
    ///
    /// Foreign checkpoints (mistral_large5) store wide-residual mixing
    /// parameters as raw logits; the reference layout stores activated
    /// weights. Verified against both checkpoints:
    ///
    /// - `read_logit` → `read_weight`: `sigmoid(x)`
    /// - `retention_logit` → `retain_weight`: `1 - maxForget + maxForget * sigmoid(x)`
    /// - `write_logit` → `write_weight`: `2 * sigmoid(x)`
    ///
    /// All other values pass through unchanged.
    private func transformValue(_ key: String, _ value: MLXArray) -> MLXArray {
        let maxForget = args.maxForget

        if key.contains("read_logit") {
            // read_weight = sigmoid(read_logit)
            return MLX.sigmoid(value)
        }
        if key.contains("retention_logit") {
            // retain_weight = 1 - maxForget + maxForget * sigmoid(retention_logit)
            return 1 - maxForget + maxForget * MLX.sigmoid(value)
        }
        if key.contains("write_logit") {
            // write_weight = 2 * sigmoid(write_logit)
            return 2 * MLX.sigmoid(value)
        }
        return value
    }

    // MARK: - Key renaming

    private func layerIndex(from key: String) -> Int? {
        guard let range = key.range(of: #"layers\.(\d+)"#, options: .regularExpression) else {
            return nil
        }
        let match = String(key[range])
        guard let numRange = match.range(of: #"\d+"#, options: .regularExpression) else { return nil }
        return Int(match[numRange])
    }

    private func isGDPLayer(_ index: Int) -> Bool {
        guard index < args.blocks.count else { return false }
        return NemoChonkConfiguration.isLinear(args.blocks[index])
    }

    /// Map foreign key names to the reference layout.
    private func renameKey(_ key: String) -> String {
        var k = key

        if k.contains(".self_attn."), let idx = layerIndex(from: k), isGDPLayer(idx) {
            k = k.replacingOccurrences(of: ".self_attn.", with: ".linear_attn.")
        }

        k = k.replacingOccurrences(of: "attention_wide_residual.read_logit", with: "attn_conn.read_weight")
        k = k.replacingOccurrences(of: "attention_wide_residual.retention_logit", with: "attn_conn.retain_weight")
        k = k.replacingOccurrences(of: "attention_wide_residual.write_logit", with: "attn_conn.write_weight")
        k = k.replacingOccurrences(of: "ffn_wide_residual.read_logit", with: "ffn_conn.read_weight")
        k = k.replacingOccurrences(of: "ffn_wide_residual.retention_logit", with: "ffn_conn.retain_weight")
        k = k.replacingOccurrences(of: "ffn_wide_residual.write_logit", with: "ffn_conn.write_weight")

        k = k.replacingOccurrences(of: "mlp.shortcut_norm.weight", with: "shortcut_pre_norm.weight")
        k = k.replacingOccurrences(of: "mlp.shortcut_wide_residual.read_logit", with: "shortcut_read_weight")

        k = k.replacingOccurrences(of: "model.wide_residual_readout.read_logit", with: "model.head_read_weight")

        k = k.replacingOccurrences(of: "linear_attn.o_norm.weight", with: "linear_attn.o_norm")

        return k
    }
}
