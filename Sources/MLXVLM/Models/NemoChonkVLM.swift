//
//  NemoChonkVLM.swift
//  Frigate
//
//  Multimodal wrapper for mistral_large5 (NemoChonk text backbone + Pixtral
//  vision tower + patch-merger projector). Reuses PixtralVision.VisionModel
//  from Pixtral.swift for the vision tower and the Mistral3-style projector
//  (norm → patch_merger → linear_1 → gelu → linear_2).
//
//  The text backbone uses NemoChonkModel from MLXLLM, with the
//  NemoChonkWeightAdapter handling foreign-layout checkpoint remapping.
//

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import MLXNN

// MARK: - Configuration

public struct NemoChonkVLMConfiguration: Codable, Sendable {
    public let textConfig: NemoChonkConfiguration
    public let visionConfig: PixtralVisionConfiguration
    public let modelType: String

    public var imageTokenIndex: Int { _imageTokenIndex ?? 10 }
    public var imageBreakTokenId: Int { _imageBreakTokenId ?? 12 }
    public var imageEndTokenId: Int { _imageEndTokenId ?? 13 }
    public var spatialMergeSize: Int { _spatialMergeSize ?? 2 }
    public var visionFeatureLayer: Int { _visionFeatureLayer ?? -1 }
    public var vocabSize: Int { textConfig.vocabSize }

    private let _imageTokenIndex: Int?
    private let _imageBreakTokenId: Int?
    private let _imageEndTokenId: Int?
    private let _spatialMergeSize: Int?
    private let _visionFeatureLayer: Int?

    enum CodingKeys: String, CodingKey {
        case textConfig = "text_config"
        case visionConfig = "vision_config"
        case modelType = "model_type"
        case _imageTokenIndex = "image_token_index"
        case _imageBreakTokenId = "image_break_token_id"
        case _imageEndTokenId = "image_end_token_id"
        case _spatialMergeSize = "spatial_merge_size"
        case _visionFeatureLayer = "vision_feature_layer"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.textConfig = try c.decode(NemoChonkConfiguration.self, forKey: .textConfig)
        self.visionConfig = try c.decode(PixtralVisionConfiguration.self, forKey: .visionConfig)
        self.modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "mistral_large5"
        self._imageTokenIndex = try c.decodeIfPresent(Int.self, forKey: ._imageTokenIndex)
        self._imageBreakTokenId = try c.decodeIfPresent(Int.self, forKey: ._imageBreakTokenId)
        self._imageEndTokenId = try c.decodeIfPresent(Int.self, forKey: ._imageEndTokenId)
        self._spatialMergeSize = try c.decodeIfPresent(Int.self, forKey: ._spatialMergeSize)
        self._visionFeatureLayer = try c.decodeIfPresent(Int.self, forKey: ._visionFeatureLayer)
    }
}

// MARK: - Unfold (im2col) for patch merging

/// Extract sliding local blocks from a batched input tensor.
/// Equivalent to PyTorch's nn.functional.unfold / im2col operation.
private func unfold(
    _ input: MLXArray,
    kernelSize: Int,
    stride: Int
) -> MLXArray {
    let (batchSize, channels, height, width) = (
        input.dim(0), input.dim(1), input.dim(2), input.dim(3))

    let heightOut = (height - kernelSize) / stride + 1
    let widthOut = (width - kernelSize) / stride + 1

    var blocks: [MLXArray] = []

    for i in Swift.stride(from: 0, to: height - kernelSize + 1, by: stride) {
        for j in Swift.stride(from: 0, to: width - kernelSize + 1, by: stride) {
            var block: [MLXArray] = []
            for di in 0..<kernelSize {
                for dj in 0..<kernelSize {
                    block.append(input[0..., 0..., i + di, j + dj])
                }
            }
            let stackedBlock = MLX.stacked(block, axis: 1).transposed(0, 2, 1)
            blocks.append(stackedBlock)
        }
    }

    let result = MLX.stacked(blocks, axis: -1)
    return result.reshaped(batchSize, channels * kernelSize * kernelSize, heightOut * widthOut)
}

// MARK: - Patch Merger

private class NemoChonkPatchMerger: Module {
    let spatialMergeSize: Int
    let patchSize: Int

    @ModuleInfo(key: "merging_layer") var mergingLayer: Linear

    init(visionConfig: PixtralVisionConfiguration, spatialMergeSize: Int) {
        self.spatialMergeSize = spatialMergeSize
        self.patchSize = visionConfig.patchSize

        let hiddenSize = visionConfig.hiddenSize
        self._mergingLayer.wrappedValue = Linear(
            hiddenSize * spatialMergeSize * spatialMergeSize,
            hiddenSize,
            bias: false
        )
    }

    func callAsFunction(_ imageFeatures: MLXArray, imageSizes: [(Int, Int)]) -> MLXArray {
        let patchSizes = imageSizes.map { (h, w) in
            (h / patchSize, w / patchSize)
        }

        let tokensPerImage = patchSizes.map { $0.0 * $0.1 }
        let d = imageFeatures.dim(-1)
        var features = imageFeatures

        var splitIndices: [Int] = []
        var currentIndex = 0
        for tokens in tokensPerImage.dropLast() {
            currentIndex += tokens
            splitIndices.append(currentIndex)
        }

        let chunks: [MLXArray]
        if splitIndices.isEmpty {
            chunks = [features[0, 0..., 0...]]
        } else {
            chunks = MLX.split(features[0], indices: splitIndices, axis: 0)
        }

        var permutedTensors: [MLXArray] = []

        for (imageIndex, imageTokens) in chunks.enumerated() {
            if imageTokens.dim(0) > 0 {
                let (h, w) = patchSizes[imageIndex]

                // Reshape to grid: (h, w, d) -> (1, d, h, w)
                let imageGrid = imageTokens.reshaped(h, w, d).transposed(2, 0, 1)[
                    .newAxis, 0..., 0..., 0...]

                // Apply unfold
                var grid = unfold(imageGrid, kernelSize: spatialMergeSize, stride: spatialMergeSize)

                // Reshape: (d * spatial_merge_size^2, -1).T
                grid = grid.reshaped(d * spatialMergeSize * spatialMergeSize, -1).transposed()
                permutedTensors.append(grid)
            }
        }

        features = MLX.concatenated(permutedTensors, axis: 0)
        features = mergingLayer(features)

        return features[.newAxis, 0..., 0...]
    }
}

// MARK: - MultiModal Projector

private class NemoChonkMultiModalProjector: Module {
    @ModuleInfo var norm: RMSNorm
    @ModuleInfo(key: "patch_merger") var patchMerger: NemoChonkPatchMerger
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo var gelu: GELU
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(config: NemoChonkVLMConfiguration) {
        self._norm.wrappedValue = RMSNorm(dimensions: config.visionConfig.hiddenSize)
        self._patchMerger.wrappedValue = NemoChonkPatchMerger(
            visionConfig: config.visionConfig,
            spatialMergeSize: config.spatialMergeSize
        )
        self._linear1.wrappedValue = Linear(
            config.visionConfig.hiddenSize,
            config.textConfig.hiddenSize,
            bias: false
        )
        self.gelu = GELU()
        self._linear2.wrappedValue = Linear(
            config.textConfig.hiddenSize,
            config.textConfig.hiddenSize,
            bias: false
        )
    }

    func callAsFunction(_ x: MLXArray, imageSizes: [(Int, Int)]) -> MLXArray {
        var result = norm(x)
        result = patchMerger(result, imageSizes: imageSizes)
        result = linear1(result)
        result = gelu(result)
        result = linear2(result)
        return result
    }
}

// MARK: - NemoChonk VLM Model

public class NemoChonkVLM: Module, VLMModel, KVCacheDimensionProvider {
    @ModuleInfo(key: "vision_tower") private var visionTower: PixtralVision.VisionModel
    @ModuleInfo(key: "language_model") private var languageModel: NemoChonkModel
    @ModuleInfo(key: "multi_modal_projector") private var multiModalProjector:
        NemoChonkMultiModalProjector

    public let config: NemoChonkVLMConfiguration
    /// Raw config.json data for the weight adapter.
    private let configurationData: Data?

    public var vocabularySize: Int { config.vocabSize }
    public var kvHeads: [Int] { languageModel.kvHeads }

    public var capabilities: LMModelCapabilities {
        languageModel.capabilities
    }

    public init(_ config: NemoChonkVLMConfiguration, configurationData: Data? = nil) {
        self.config = config
        self.configurationData = configurationData

        self._visionTower.wrappedValue = PixtralVision.VisionModel(config.visionConfig)
        self._languageModel.wrappedValue = NemoChonkModel(
            config.textConfig,
            configurationData: configurationData ?? Data()
        )
        self._multiModalProjector.wrappedValue = NemoChonkMultiModalProjector(config: config)
    }

    // MARK: - Input Embedding (text + image merge)

    private func getInputEmbeddings(
        inputIds: MLXArray?,
        pixelValues: MLXArray?,
        imageSizes: [(Int, Int)]?
    ) throws -> MLXArray {
        guard var pixelValues, let imageSizes else {
            guard let inputIds else {
                fatalError("Either inputIds or pixelValues must be provided")
            }
            return languageModel.model.embedTokens(inputIds)
        }

        guard let inputIds else {
            fatalError("inputIds required when pixelValues provided")
        }

        let inputsEmbeds = languageModel.model.embedTokens(inputIds)

        // Handle 3D pixel values (missing batch dimension)
        if pixelValues.ndim == 3 {
            pixelValues = pixelValues.expandedDimensions(axis: 0)
        }

        // Process through vision tower
        let (_, _, hiddenStates) = visionTower(
            pixelValues.transposed(0, 2, 3, 1),
            outputHiddenStates: true
        )

        guard let hiddenStates else {
            fatalError("Vision model must return hidden states")
        }

        let layerIndex =
            config.visionFeatureLayer < 0
            ? hiddenStates.count + config.visionFeatureLayer
            : config.visionFeatureLayer
        let selectedFeatures = hiddenStates[layerIndex]

        // Project to text space
        let imageFeatures = multiModalProjector(selectedFeatures, imageSizes: imageSizes)

        // Merge embeddings at [IMG] token positions
        return try mergeInputIdsWithImageFeatures(
            imageTokenIndex: config.imageTokenIndex,
            imageFeatures: imageFeatures,
            inputsEmbeds: inputsEmbeds,
            inputIds: inputIds
        )
    }

    private func mergeInputIdsWithImageFeatures(
        imageTokenIndex: Int,
        imageFeatures: MLXArray,
        inputsEmbeds: MLXArray,
        inputIds: MLXArray
    ) throws -> MLXArray {
        let numImagePatches = imageFeatures.dim(1)

        let inputIdArray: [Int32] = inputIds[0].asArray(Int32.self)
        let imagePositions = inputIdArray.enumerated().compactMap {
            $1 == Int32(imageTokenIndex) ? $0 : nil
        }

        guard imagePositions.count == numImagePatches else {
            throw VLMError.processing(
                "Image token count (\(imagePositions.count)) does not match image patches (\(numImagePatches))."
            )
        }

        var textSegments: [MLXArray] = []
        var startIdx = 0

        for position in imagePositions {
            textSegments.append(inputsEmbeds[0..., startIdx..<position, 0...])
            startIdx = position + 1
        }

        let splitIndices = Array(1..<numImagePatches)
        let imageEmbeddings = MLX.split(imageFeatures, indices: splitIndices, axis: 1)

        var finalEmbeddings: [MLXArray] = []
        for (text, image) in zip(textSegments, imageEmbeddings) {
            finalEmbeddings.append(text)
            finalEmbeddings.append(image)
        }

        finalEmbeddings.append(inputsEmbeds[0..., startIdx..., 0...])

        return MLX.concatenated(finalEmbeddings, axis: 1)
    }

    // MARK: - LanguageModel conformance

    public func prepare(
        _ input: LMInput, cache: [KVCache], state _: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        var inputIds = input.text.tokens
        if inputIds.ndim == 1 { inputIds = inputIds.expandedDimensions(axis: 0) }
        let pixelValues = input.image?.pixels

        let imageSizes: [(Int, Int)]?
        if let frames = input.image?.frames {
            imageSizes = frames.map { ($0.h, $0.w) }
        } else if pixelValues != nil {
            imageSizes = [(config.visionConfig.imageSize, config.visionConfig.imageSize)]
        } else {
            imageSizes = nil
        }

        let embeddings = try getInputEmbeddings(
            inputIds: inputIds,
            pixelValues: pixelValues,
            imageSizes: imageSizes
        )

        let totalPositions = embeddings.dim(1)
        let processed = try prefill.forEachChunk(total: totalPositions) { range in
            _ = languageModel(
                inputIds[0..., range], cache: cache,
                inputsEmbeds: embeddings[0..., range, 0...])
            asyncEval(cache)
        }
        if processed > 0 { eval(cache) }
        let logits = languageModel(
            inputIds[0..., processed...], cache: cache,
            inputsEmbeds: embeddings[0..., processed..., 0...])
        prefill.progress?(totalPositions, totalPositions)
        return .logits(.init(logits: logits))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        languageModel.newCache(parameters: parameters)
    }

    // MARK: - Checkpoint Preparation

    /// Route checkpoint keys to the correct submodules and apply the
    /// NemoChonk weight adapter to text backbone keys.
    public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
        var checkpoint = checkpoint

        // Separate keys by component
        var textWeights: [String: MLXArray] = [:]
        var visionWeights: [String: MLXArray] = [:]
        var projectorWeights: [String: MLXArray] = [:]

        for (key, value) in checkpoint.weights {
            if key.hasPrefix("vision_tower.") {
                visionWeights[key] = value
            } else if key.hasPrefix("multi_modal_projector.") {
                projectorWeights[key] = value
            } else if key.contains(".mtp.") || key.hasPrefix("mtp.") {
                // MTP weights filtered for now (speculative decoding is a separate phase)
                continue
            } else {
                textWeights[key] = value
            }
        }

        // Apply NemoChonk weight adapter to text keys
        let textConfig = config.textConfig
        if let configData = configurationData {
            let adapter = try NemoChonkWeightAdapter(configData: configData, args: textConfig)
            textWeights = adapter.remap(textWeights)
            if let perLayer = checkpoint.perLayerQuantization {
                let remapped = adapter.remapPerLayerQuantization(perLayer)
                // The VLM wraps the text model under `language_model.`, so
                // perLayerQuantization keys need the same prefix as the
                // weight keys for quantize(model:) to resolve them.
                var prefixed: [String: BaseConfiguration.QuantizationOption] = [:]
                for (key, option) in remapped.perLayerQuantization {
                    prefixed["language_model." + key] = option
                }
                checkpoint.perLayerQuantization = BaseConfiguration.PerLayerQuantization(
                    quantization: remapped.quantization,
                    perLayerQuantization: prefixed
                )
            }
        }

        // Apply sanitize-style float32 conversion for text parameters
        for (key, value) in textWeights {
            if key.hasSuffix("router_biases") || key.hasSuffix("A_log") || key.hasSuffix("dt_bias") {
                if value.dtype != .float32 {
                    textWeights[key] = value.asType(.float32)
                }
            }
        }

        // Rebuild with proper module paths
        var result: [String: MLXArray] = [:]

        // Vision: vision_tower.X → vision_tower.vision_model.X
        for (key, value) in visionWeights {
            let newKey = key.replacingOccurrences(
                of: "vision_tower.", with: "vision_tower.vision_model.")
            result[newKey] = value
        }

        // Projector: keys already match module paths
        for (key, value) in projectorWeights {
            result[key] = value
        }

        // Text: adapter output keys are model.X / lm_head.X → language_model.model.X / language_model.lm_head.X
        for (key, value) in textWeights {
            if key.hasPrefix("model.") || key.hasPrefix("lm_head.") {
                result["language_model." + key] = value
            } else {
                // Embed tokens, norm, etc. that were already under model.
                result["language_model." + key] = value
            }
        }

        checkpoint.weights = result
        return checkpoint
    }

    // MARK: - LoRA

    public var loraLayers: [Module] {
        languageModel.loraLayers
    }
}

// MARK: - Chat Conventions

extension NemoChonkVLM {
    public var toolCallFormat: ToolCallFormat? { .mistral }
}
