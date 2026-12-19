//
//  NemoChonkOwnVision.swift
//  Frigate
//
//  A mistral_large5 text model (MLXLLM's NemoChonkModel, loaded without its
//  tower) reading a picture with the Pixtral vision tower and projector its
//  checkpoint carries. Built over the loaded model's own arrays — the text
//  backbone's parameters are shared, never copied; only `vision_tower.*` and
//  `multi_modal_projector.*` are read from the checkpoint.
//

import CoreGraphics
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import MLXNN

public final class NemoChonkOwnVision: OwnVision, @unchecked Sendable {
    let model: NemoChonkVLM
    let processor: PixtralProcessor
    let tokenizer: any Tokenizer
    let stops: Set<Int>

    init(model: NemoChonkVLM, processor: PixtralProcessor, tokenizer: any Tokenizer, stops: Set<Int>) {
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        self.stops = stops
    }

    static let towerPrefix = "vision_tower."
    static let projectorPrefix = "multi_modal_projector."

    /// The tower and projector of the checkpoint in `directory`, over `text` (the NemoChonkModel the host loaded
    /// from there); nil when the checkpoint is not a mistral_large5 or carries no vision tensors.
    public static func over(_ text: any LanguageModel, tokenizer: any Tokenizer, directory: URL) async throws -> NemoChonkOwnVision? {
        let data = try Data(contentsOf: directory.appending(component: "config.json"))
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: data)
        guard base.modelType == "mistral_large5" else { return nil }

        // Load vision tower + projector weights from the checkpoint.
        var vision: [String: MLXArray] = [:]
        for url in try OwnVisionCheckpoint.files(in: directory, prefix: towerPrefix) {
            for (key, value) in try loadArrays(url: url) where key.hasPrefix(towerPrefix) { vision[key] = value }
        }
        var projector: [String: MLXArray] = [:]
        for url in try OwnVisionCheckpoint.files(in: directory, prefix: projectorPrefix) {
            for (key, value) in try loadArrays(url: url) where key.hasPrefix(projectorPrefix) { projector[key] = value }
        }
        guard !vision.isEmpty else { return nil }

        // Create the VLM via the registry.
        guard let model = try await VLMTypeRegistry.shared.createModel(configuration: data, modelType: base.modelType) as? NemoChonkVLM
        else { return nil }

        // Share the loaded text model's parameters. The loaded NemoChonkModel stores
        // them as `model.*` / `lm_head.*`; the VLM expects `language_model.model.*` /
        // `language_model.lm_head.*`.
        var shared: [String: MLXArray] = [:]
        for (key, value) in text.parameters().flattened() {
            if key.hasPrefix("model.") || key.hasPrefix("lm_head.") {
                shared["language_model." + key] = value
            }
        }
        guard !shared.isEmpty else { return nil }

        // Quantize the VLM's text backbone to match the shared arrays.
        if let perLayer = base.perLayerQuantization {
            var prefixed: [String: BaseConfiguration.QuantizationOption] = [:]
            for (key, option) in perLayer.perLayerQuantization {
                prefixed["language_model." + key] = option
            }
            let vlPerLayer = BaseConfiguration.PerLayerQuantization(
                quantization: perLayer.quantization,
                perLayerQuantization: prefixed
            )
            quantize(model: model) { path, _ in
                guard shared["\(path).scales"] != nil else { return nil }
                return vlPerLayer.quantization(layer: path)?.asTuple
            }
        }

        // Remap vision tower keys: `vision_tower.X` → `vision_tower.vision_model.X`.
        var remappedVision: [String: MLXArray] = [:]
        for (key, value) in vision {
            let newKey = key.replacingOccurrences(of: "vision_tower.", with: "vision_tower.vision_model.")
            remappedVision[newKey] = value
        }

        // Merge: shared text + remapped vision + projector.
        let merged = shared.merging(remappedVision) { first, _ in first }
            .merging(projector) { first, _ in first }
        try model.update(parameters: ModuleParameters.unflattened(merged), verify: [.all])
        eval(model.parameters().flattened().filter {
            $0.0.hasPrefix(towerPrefix) || $0.0.hasPrefix(projectorPrefix)
        }.map(\.1))

        // Build the processor from the checkpoint's preprocessor config.
        let preprocessorData = try? Data(contentsOf: directory.appending(component: "preprocessor_config.json"))
        let processorConfig: PixtralProcessorConfiguration
        if let preprocessorData,
           let config = try? JSONDecoder().decode(PixtralProcessorConfiguration.self, from: preprocessorData) {
            processorConfig = config
        } else {
            // Fallback: derive from the VLM's vision config.
            let vc = model.config.visionConfig
            processorConfig = PixtralProcessorConfiguration(
                imageProcessor: PixtralProcessorConfiguration.ImageProcessorConfig(
                    imageMean: [0.5, 0.5, 0.5],
                    imageStd: [0.5, 0.5, 0.5],
                    size: .init(width: nil, height: nil, longestEdge: 1540),
                    patchSize: vc.patchSize,
                    doNormalize: true,
                    doRescale: true,
                    doResize: true,
                    rescaleFactor: 1.0 / 255.0
                ),
                imageToken: "[IMG]",
                imageBreakToken: "[IMG_BREAK]",
                imageEndToken: "[IMG_END]",
                patchSize: vc.patchSize
            )
        }
        let processor = PixtralProcessor(processorConfig, tokenizer: tokenizer)

        var stops = base.effectiveEOSTokenIds
        if let eos = tokenizer.eosTokenId { stops.insert(eos) }
        for token in ["[/INST]", "</s>"] {
            if let id = tokenizer.convertTokenToId(token) { stops.insert(id) }
        }

        return NemoChonkOwnVision(model: model, processor: processor, tokenizer: tokenizer, stops: stops)
    }

    public func reader(image: CGImage, question: String, maxTokens: Int) async throws -> @Sendable () throws -> String {
        let input = UserInput(chat: [.user(question, images: [.ciImage(CIImage(cgImage: image))])])
        let prepared = Prepared(input: try processor.prepare(input: input))
        return { [self] in
            try withError {
                let iterator = try TokenIterator(input: prepared.input, model: model,
                                                 parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0))
                var tokens: [Int] = []
                for token in iterator {
                    if stops.contains(token) { break }
                    tokens.append(token)
                }
                return tokenizer.decode(tokenIds: tokens, skipSpecialTokens: true)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
    }
}

/// The processed picture and prompt, read only by the forward that follows.
private final class Prepared: @unchecked Sendable {
    let input: LMInput
    init(input: LMInput) { self.input = input }
}
