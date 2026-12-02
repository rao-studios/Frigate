// Copied from https://github.com/ml-explore/mlx-swift-examples/blob/main/Libraries/Embedders/Load.swift

import Foundation
@preconcurrency import Hub
import MLX
import MLXNN
import MLXRandom
import Tokenizers

struct EmbedderError: Error {
    let message: String
}

func prepareModelDirectory(
    hub: HubApi, configuration: ModelConfiguration,
    progressHandler: @Sendable @escaping (Progress) -> Void
) async throws -> URL {
    do {
        switch configuration.id {
        case .id(let id):
            // download the model weights
            let repo = Hub.Repo(id: id)
            let modelFiles = ["*.safetensors", "config.json"]
            return try await hub.snapshot(
                from: repo, matching: modelFiles, progressHandler: progressHandler)

        case .directory(let directory):
            return directory
        }
    } catch Hub.HubClientError.authorizationRequired {
        // an authorizationRequired means (typically) that the named repo doesn't exist on
        // on the server so retry with local only configuration
        return configuration.modelDirectory(hub: hub)
    } catch {
        let nserror = error as NSError
        if nserror.domain == NSURLErrorDomain && nserror.code == NSURLErrorNotConnectedToInternet {
            // Error Domain=NSURLErrorDomain Code=-1009 "The Internet connection appears to be offline."
            // fall back to the local directory
            return configuration.modelDirectory(hub: hub)
        } else {
            throw error
        }
    }
}

/// Load and return the model and tokenizer
public func load(
    hub: HubApi = HubApi(), configuration: ModelConfiguration,
    progressHandler: @Sendable @escaping (Progress) -> Void = { _ in }
) async throws -> (EmbeddingModel, Tokenizer) {
    let modelDirectory = try await prepareModelDirectory(
        hub: hub, configuration: configuration, progressHandler: progressHandler)
    let model = try loadSynchronous(modelDirectory: modelDirectory)
    let tokenizer = try await loadTokenizer(configuration: configuration, hub: hub)

    return (model, tokenizer)
}

func loadSynchronous(modelDirectory: URL) throws -> EmbeddingModel {
    // A snapshot folder that is itself a symlink (a copy kept elsewhere, linked into the
    // Hub layout) enumerates as empty — FileManager does not descend into it — and every
    // weight would be "missing". Walk the real folder.
    let modelDirectory = modelDirectory.resolvingSymlinksInPath()

    // create the model (no weights loaded)
    let configurationURL = modelDirectory.appending(component: "config.json")
    let baseConfig = try JSONDecoder().decode(
        BaseConfiguration.self, from: Data(contentsOf: configurationURL))

    let model = try baseConfig.modelType.createModel(configuration: configurationURL)

    // per-model cleanup, then the weights go in
    let weights = model.sanitize(weights: try snapshotWeights(in: modelDirectory))
    try install(weights, in: model, quantization: baseConfig.quantization)

    return model
}

/// Every array in a snapshot folder's `.safetensors` files, by name. Nothing is read
/// from disk until an array is evaluated, so a caller that keeps one tower's keys pays
/// for that tower only.
func snapshotWeights(in modelDirectory: URL) throws -> [String: MLXArray] {
    var weights = [String: MLXArray]()
    let enumerator = FileManager.default.enumerator(
        at: modelDirectory, includingPropertiesForKeys: nil)!
    for case let url as URL in enumerator {
        if url.pathExtension == "safetensors" {
            let w = try loadArrays(url: url)
            for (key, value) in w {
                weights[key] = value
            }
        }
    }
    return weights
}

/// Puts `weights` into `model`, every key accounted for. A layer is quantized when the
/// weights carry its `.scales`, so one snapshot may hold quantized and full layers side
/// by side (a quantized text tower beside a bfloat16 picture tower).
func install(
    _ weights: [String: MLXArray], in model: Module, quantization: BaseConfiguration.Quantization?
) throws {
    if let quantization {
        quantize(model: model, groupSize: quantization.groupSize, bits: quantization.bits) {
            path, module in
            weights["\(path).scales"] != nil
        }
    }

    let parameters = ModuleParameters.unflattened(weights)
    try model.update(parameters: parameters, verify: [.all])

    eval(model)
}

/// Load and return the model and tokenizer wrapped in a ``ModelContainer`` (provides
/// thread safe access).
public func loadModelContainer(
    hub: HubApi = HubApi(), configuration: ModelConfiguration,
    progressHandler: @Sendable @escaping (Progress) -> Void = { _ in }
) async throws -> ModelContainer {
    let modelDirectory = try await prepareModelDirectory(
        hub: hub, configuration: configuration, progressHandler: progressHandler)
    return try await ModelContainer(
        hub: hub, modelDirectory: modelDirectory, configuration: configuration)
}
