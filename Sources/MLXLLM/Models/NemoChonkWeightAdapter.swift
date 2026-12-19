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
//    `qkv_proj` → q/k/v (DSA)
//  - Dequantization: packed U32 + scales + biases → BF16 via MLX.dequantized()
//  - Filtering: vision tower, projector, MTP weights dropped (handled separately)
//
//  The adapter is purely functional: it takes raw checkpoint weights and the
//  model configuration, and returns weights in the layout NemoChonkModel expects.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Per-tensor quantization parameters parsed from the checkpoint's config.
struct TensorQuantInfo: Sendable {
    let bits: Int
    let groupSize: Int
    let mode: QuantizationMode
}

/// Remaps checkpoint weights from foreign NemoChonk-family layouts to the
/// rao-studios reference layout that `NemoChonkModel` expects.
///
/// Detection is driven by what's present in the weight keys, not by a
/// hardcoded model type: if `language_model.` prefixes or fused projections
/// (`wqkv_gate`, `qkv_proj`, `w_decay_beta`) are detected, the corresponding
/// transforms are applied. Checkpoints already in the reference layout pass
/// through unchanged.
struct NemoChonkWeightAdapter: Sendable {
    let args: NemoChonkConfiguration
    let defaultQuant: TensorQuantInfo
    let perTensorQuant: [String: TensorQuantInfo]

    /// Parse the adapter from the raw config.json data and resolved configuration.
    init(configData: Data, args: NemoChonkConfiguration) throws {
        self.args = args
        let json = try JSONSerialization.jsonObject(with: configData) as? [String: Any] ?? [:]
        let quant = json["quantization"] as? [String: Any]
            ?? json["quantization_config"] as? [String: Any]
            ?? [:]

        // Default quantization (top-level group_size/bits/mode).
        let defaultBits = quant["bits"] as? Int ?? 4
        let defaultGroup = quant["group_size"] as? Int ?? 64
        let defaultMode = Self.parseMode(quant["mode"] as? String ?? "affine")
        self.defaultQuant = TensorQuantInfo(bits: defaultBits, groupSize: defaultGroup, mode: defaultMode)

        // Per-tensor overrides (keys that aren't "bits"/"group_size"/"mode").
        var perTensor: [String: TensorQuantInfo] = [:]
        for (key, value) in quant {
            guard key != "bits", key != "group_size", key != "mode",
                  let dict = value as? [String: Any] else { continue }
            let bits = dict["bits"] as? Int ?? defaultBits
            let group = dict["group_size"] as? Int ?? defaultGroup
            let mode = Self.parseMode(dict["mode"] as? String ?? "affine")
            perTensor[key] = TensorQuantInfo(bits: bits, groupSize: group, mode: mode)
        }
        self.perTensorQuant = perTensor
    }

    private static func parseMode(_ raw: String) -> QuantizationMode {
        switch raw.lowercased() {
        case "mxfp4": return .mxfp4
        case "mxfp8": return .mxfp8
        default: return .affine
        }
    }

    // MARK: - Main entry point

    /// Remap raw checkpoint weights to the reference layout.
    func remap(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        // Step 1: Detect and dequantize quantized triplets (weight + scales + biases).
        let dequantized = dequantizeAll(weights)

        var result: [String: MLXArray] = [:]
        for (key, value) in dequantized {
            // Step 2: Filter unwanted components.
            if shouldFilter(key) { continue }

            // Step 3: Strip the `language_model.` prefix.
            let stripped = stripPrefix(key)

            // Step 4: Split fused projections.
            if let parts = splitFused(stripped, value) {
                for (k, v) in parts { result[k] = v }
                continue
            }

            // Step 5: Rename keys to the reference layout.
            let renamed = renameKey(stripped)
            result[renamed] = value
        }
        return result
    }

    // MARK: - Filtering

    private func shouldFilter(_ key: String) -> Bool {
        // Vision tower and projector are handled by a separate OwnVision module.
        if key.contains("vision_tower.") || key.contains("vision_encoder.") { return true }
        if key.contains("multi_modal_projector.") || key.contains("mm_projector.") { return true }
        if key.contains("patch_merger.") || key.contains("pre_mm_projector") { return true }
        // MTP weights are handled by a separate speculative decoding module.
        if key.contains(".mtp.") || key.hasPrefix("mtp.") || key.contains("mtp.layers.") { return true }
        // Quantization metadata keys are consumed during dequantization.
        if key.hasSuffix(".qscale_weight") || key.hasSuffix(".qscale_bias") { return true }
        return false
    }

    // MARK: - Prefix stripping

    private func stripPrefix(_ key: String) -> String {
        var k = key
        // `language_model.model.layers.N...` → `model.layers.N...`
        if k.hasPrefix("language_model.model.") {
            k = String(k.dropFirst("language_model.".count))
        } else if k.hasPrefix("language_model.") {
            // `language_model.lm_head...` → `lm_head...`
            k = String(k.dropFirst("language_model.".count))
        }
        return k
    }

    // MARK: - Dequantization

    /// Find quantized triplets (`.weight` + `.scales` + optional `.biases`) and
    /// dequantize them. Non-quantized weights pass through unchanged.
    ///
    /// Two passes: first identify all quantized base keys and their scales/biases,
    /// then build the result. This avoids dictionary-ordering issues where
    /// `.scales` might be encountered before `.weight`.
    private func dequantizeAll(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        // Pass 1: identify quantized triplets. A key is a quantized weight if
        // it ends in `.weight` and a sibling `.scales` key exists.
        var quantizedBases: [String: (scales: MLXArray, biases: MLXArray?)] = [:]
        var scalesAndBiasesKeys: Set<String> = []

        for key in weights.keys {
            guard key.hasSuffix(".weight") else { continue }
            let baseKey = String(key.dropLast(".weight".count))
            let scalesKey = baseKey + ".scales"
            guard let scales = weights[scalesKey] else { continue }
            let biases = weights[baseKey + ".biases"]
            quantizedBases[key] = (scales, biases)
            scalesAndBiasesKeys.insert(scalesKey)
            if biases != nil { scalesAndBiasesKeys.insert(baseKey + ".biases") }
        }

        // Pass 2: build result — dequantize quantized weights, pass through
        // everything else except scales/biases keys.
        var result: [String: MLXArray] = [:]
        for (key, value) in weights {
            if scalesAndBiasesKeys.contains(key) { continue }

            if let (scales, biases) = quantizedBases[key] {
                let quant = quantInfo(for: key)
                result[key] = dequantized(
                    value, scales: scales, biases: biases,
                    groupSize: quant.groupSize, bits: quant.bits, mode: quant.mode,
                    dtype: .bfloat16
                )
            } else {
                result[key] = value
            }
        }

        return result
    }

    private func quantInfo(for key: String) -> TensorQuantInfo {
        // Config per-tensor keys omit the `.weight` suffix:
        // `language_model.model.layers.0.self_attn.o_proj` matches weight key
        // `language_model.model.layers.0.self_attn.o_proj.weight`.
        let baseKey = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key

        let candidates = [
            baseKey,
            key,
            "language_model." + baseKey,
            "language_model.model." + baseKey,
        ]
        for candidate in candidates {
            if let info = perTensorQuant[candidate] { return info }
        }
        return defaultQuant
    }

    // MARK: - Fused projection splitting

    /// Detect and split fused projection matrices into their component parts.
    /// Returns nil when the key is not a fused projection.
    ///
    /// Input key format: `model.layers.N.self_attn.wqkv_gate.weight`
    /// Output keys: `model.layers.N.linear_attn.q_proj.weight`, etc.
    private func splitFused(_ key: String, _ value: MLXArray) -> [(String, MLXArray)]? {
        let H = args.gdpNQkHeads          // 24
        let Dk = args.gdpQkHeadDim        // 128
        let Dv = args.gdpVHeadDim         // 64
        let R = args.gdpNumHouseholder    // 3

        // Strip `.weight` suffix to get the base module path.
        let baseKey = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key

        // GDP fused QKV + gate: wqkv_gate → q_proj, k_proj, v_proj, o_gate
        if baseKey.contains("self_attn.wqkv_gate") {
            let base = baseKey.replacingOccurrences(of: "self_attn.wqkv_gate", with: "linear_attn")
            let qDim = H * Dk               // 3072
            let kDim = H * Dk * R           // 9216
            let vDim = H * Dv * R           // 4608
            let gateDim = H * Dv            // 1536
            // Total: 18432
            guard value.dim(0) == qDim + kDim + vDim + gateDim else { return nil }
            return [
                (base + ".q_proj.weight", value[0..<qDim, 0...]),
                (base + ".k_proj.weight", value[qDim..<(qDim + kDim), 0...]),
                (base + ".v_proj.weight", value[(qDim + kDim)..<(qDim + kDim + vDim), 0...]),
                (base + ".o_gate.weight", value[(qDim + kDim + vDim)..<value.dim(0), 0...]),
            ]
        }

        // GDP fused decay + beta: w_decay_beta → decay_proj, beta_proj
        if baseKey.contains("self_attn.w_decay_beta") {
            let base = baseKey.replacingOccurrences(of: "self_attn.w_decay_beta", with: "linear_attn")
            let decayDim = H                // 24
            let betaDim = H * R             // 72
            guard value.dim(0) == decayDim + betaDim else { return nil }
            return [
                (base + ".decay_proj.weight", value[0..<decayDim, 0...]),
                (base + ".beta_proj.weight", value[decayDim..<value.dim(0), 0...]),
            ]
        }

        // DSA fused QKV: qkv_proj → q_proj, k_proj, v_proj
        if baseKey.contains("self_attn.qkv_proj") {
            let base = baseKey.replacingOccurrences(of: "self_attn.qkv_proj", with: "self_attn")
            let numHeads = args.numAttentionHeads    // 16
            let numKVHeads = args.numKeyValueHeads   // 1
            let headDim = args.headDim               // 256
            let qDim = numHeads * headDim            // 4096
            let kvDim = numKVHeads * headDim         // 256
            guard value.dim(0) == qDim + 2 * kvDim else { return nil }
            return [
                (base + ".q_proj.weight", value[0..<qDim, 0...]),
                (base + ".k_proj.weight", value[qDim..<(qDim + kvDim), 0...]),
                (base + ".v_proj.weight", value[(qDim + kvDim)..<value.dim(0), 0...]),
            ]
        }

        return nil
    }

    // MARK: - Key renaming

    /// Extract the layer index from a key like `model.layers.N....`.
    /// Returns nil if the key doesn't contain a layer index.
    private func layerIndex(from key: String) -> Int? {
        guard let range = key.range(of: #"layers\.(\d+)"#, options: .regularExpression) else {
            return nil
        }
        let match = String(key[range])
        guard let numRange = match.range(of: #"\d+"#, options: .regularExpression) else { return nil }
        return Int(match[numRange])
    }

    /// Check whether the layer at the given index is a GDP (linear attention) layer.
    private func isGDPLayer(_ index: Int) -> Bool {
        guard index < args.blocks.count else { return false }
        return NemoChonkConfiguration.isLinear(args.blocks[index])
    }

    /// Map foreign key names to the reference layout. Applied after prefix
    /// stripping and fused splitting.
    private func renameKey(_ key: String) -> String {
        var k = key

        // GDP layers: `self_attn` → `linear_attn`. Use the block pattern to
        // determine layer type rather than key content, since `o_proj` appears
        // in both GDP and DSA layers.
        if k.contains(".self_attn."), let idx = layerIndex(from: k), isGDPLayer(idx) {
            k = k.replacingOccurrences(of: ".self_attn.", with: ".linear_attn.")
        }

        // Wide residual connection renames.
        k = k.replacingOccurrences(of: "attention_wide_residual.read_logit", with: "attn_conn.read_weight")
        k = k.replacingOccurrences(of: "attention_wide_residual.retention_logit", with: "attn_conn.retain_weight")
        k = k.replacingOccurrences(of: "attention_wide_residual.write_logit", with: "attn_conn.write_weight")
        k = k.replacingOccurrences(of: "ffn_wide_residual.read_logit", with: "ffn_conn.read_weight")
        k = k.replacingOccurrences(of: "ffn_wide_residual.retention_logit", with: "ffn_conn.retain_weight")
        k = k.replacingOccurrences(of: "ffn_wide_residual.write_logit", with: "ffn_conn.write_weight")

        // Shortcut (MoE pre-mixer read) renames.
        k = k.replacingOccurrences(of: "mlp.shortcut_norm.weight", with: "shortcut_pre_norm.weight")
        k = k.replacingOccurrences(of: "mlp.shortcut_wide_residual.read_logit", with: "shortcut_read_weight")

        // Final head readout.
        k = k.replacingOccurrences(of: "model.wide_residual_readout.read_logit", with: "model.head_read_weight")

        // o_norm: reference stores as a bare parameter, not a module.
        k = k.replacingOccurrences(of: "linear_attn.o_norm.weight", with: "linear_attn.o_norm")

        return k
    }
}
