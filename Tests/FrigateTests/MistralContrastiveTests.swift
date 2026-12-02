//
//  MistralContrastiveTests.swift
//  FrigateTests
//
//  WHAT: Mistral's two-tower embedder in mlx_embeddings (`model_type: mistral_contrastive`)
//        — the text tower as an EmbeddingModel, the picture tower read from the same
//        snapshot on first use — held to vectors upstream's own code produced.
//  HOW:  Fixtures/mistral-contrastive is a tiny model with seeded random weights under
//        upstream's key names (both towers, the video encoder, logit_scale), and what
//        modeling_mistral_contrastive.py at the pinned revision returns for it
//        (scripts/embedders/make_mistral_goldens.py). Decoding runs anywhere; anything
//        that allocates arrays is gated like Qwen3BidirectionalTests.
//

import Foundation
import MLX
import MLXNN
@testable import mlx_embeddings
import Testing

private var mlxFunctional: Bool {
    #if os(Linux)
    return true
    #else
    return ProcessInfo.processInfo.environment["FRIGATE_MLX_TESTS"] == "1"
    #endif
}

enum MistralFixture {
    static let directory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("Fixtures/mistral-contrastive")

    struct Golden: Decodable {
        struct Text: Decodable {
            let rows: [[Int32]]
            let pad: Int32
            let width: Int
            let vectors: [[Float]]
        }
        struct FirstEOS: Decodable {
            let row: [Int32]
            let vector: [Float]
        }
        struct Picture: Decodable {
            let height: Int
            let width: Int
            let vector: [Float]
        }
        struct Resize: Decodable {
            let width: Int
            let height: Int
            let what: String
            let longest: Int
            let toWidth: Int
            let toHeight: Int
            let file: String
            enum CodingKeys: String, CodingKey {
                case width, height, what, longest, file
                case toWidth = "to_width"
                case toHeight = "to_height"
            }
        }
        struct Size: Decodable {
            let width: Int
            let height: Int
            let toWidth: Int
            let toHeight: Int
            enum CodingKeys: String, CodingKey {
                case width, height
                case toWidth = "to_width"
                case toHeight = "to_height"
            }
        }
        let text: Text
        let firstEOS: FirstEOS
        let pictures: [Picture]
        let resize: [Resize]
        let sizes: [Size]
        enum CodingKeys: String, CodingKey {
            case text, pictures, resize, sizes
            case firstEOS = "first_eos"
        }
    }

    static func golden() throws -> Golden {
        try JSONDecoder().decode(Golden.self, from: Data(contentsOf: directory.appending(path: "golden.json")))
    }

    /// The largest difference between two vectors' components.
    static func gap(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).map { abs($0 - $1) }.max() ?? .infinity
    }
}

@Suite("Mistral contrastive config")
struct MistralContrastiveConfigTests {

    @Test func bothTowersDecode() throws {
        let config = try JSONDecoder().decode(
            MistralContrastiveConfiguration.self,
            from: Data(contentsOf: MistralFixture.directory.appending(path: "config.json")))
        #expect(config.eosTokenId == 2)
        #expect(config.textDim == 32 && config.textHiddenLayers == 2 && config.textHeadDim == 16)
        #expect(config.visionDim == 32 && config.patchSize == 14 && config.spatialMergeSize == 2)
        #expect(config.projectionDim == 16)
        #expect(config.lnPre == true)
    }
}

@Suite("Mistral contrastive model", .enabled(if: mlxFunctional))
struct MistralContrastiveModelTests {

    /// Through the loader hosts use: the model type picked by the config, the text
    /// tower's keys taken out of a checkpoint that also holds the other towers, every
    /// key verified.
    static func loaded(from directory: URL = MistralFixture.directory) throws -> MistralContrastiveModel {
        try #require(try loadSynchronous(modelDirectory: directory) as? MistralContrastiveModel)
    }

    static func embed(_ model: MistralContrastiveModel, _ rows: [[Int32]], pad: Int32, width: Int, masked: Bool = true)
        -> [[Float]]
    {
        let ids = MLX.stacked(rows.map { MLXArray($0 + Array(repeating: pad, count: width - $0.count)) })
        let mask = MLX.stacked(rows.map {
            MLXArray(Array(repeating: true, count: $0.count) + Array(repeating: false, count: width - $0.count))
        })
        let out = model(ids, positionIds: nil, tokenTypeIds: nil, attentionMask: masked ? mask : nil).textEmbeds
        eval(out)
        let flat = out.asArray(Float.self)
        let dimension = out.dim(1)
        return (0..<rows.count).map { Array(flat[$0 * dimension ..< ($0 + 1) * dimension]) }
    }

    /// sin(0.37 · index) · 1.5 over (row, column, channel): the pixels the fixture's
    /// script gave upstream.
    static func pictureValues(height: Int, width: Int) -> MLXArray {
        let values = (0..<(height * width * 3)).map { Float(sin(0.37 * Double($0)) * 1.5) }
        return MLXArray(values, [1, height, width, 3])
    }

    @Test func aPaddedBatchMatchesUpstream() throws {
        let golden = try MistralFixture.golden()
        let model = try Self.loaded()
        let vectors = Self.embed(model, golden.text.rows, pad: golden.text.pad, width: golden.text.width)
        for (ours, theirs) in zip(vectors, golden.text.vectors) {
            #expect(MistralFixture.gap(ours, theirs) < 2e-4)
        }
    }

    /// Upstream's own rule, kept for a caller that passes no mask.
    @Test func withNoMaskTheFirstEOSIsRead() throws {
        let golden = try MistralFixture.golden()
        let model = try Self.loaded()
        let row = golden.firstEOS.row
        let vector = Self.embed(model, [row], pad: golden.text.pad, width: row.count, masked: false)[0]
        #expect(MistralFixture.gap(vector, golden.firstEOS.vector) < 2e-4)
    }

    /// A text that holds the EOS string of its own (`</s>` in HTML) is read at its end,
    /// not cut at that point, and padding after it changes nothing.
    @Test func aTextHoldingAnEOSIsReadAtItsEnd() throws {
        let golden = try MistralFixture.golden()
        let model = try Self.loaded()
        let row = golden.firstEOS.row
        let alone = Self.embed(model, [row], pad: golden.text.pad, width: row.count)[0]
        let padded = Self.embed(model, [row], pad: golden.text.pad, width: row.count + 6)[0]
        #expect(MistralFixture.gap(alone, golden.firstEOS.vector) > 1e-2)
        #expect(MistralFixture.gap(alone, padded) < 1e-5)
    }

    @Test func textAloneLeavesThePictureTowerOnDisk() throws {
        let model = try Self.loaded()
        #expect(!model.pictureTowerIsLoaded)
        #expect(throws: (any Error).self) {
            _ = try model.embedPictures(Self.pictureValues(height: 28, width: 28))
        }
    }

    /// Three grids: wide, a single merged token, tall. A wrong patch order, rotary axis
    /// or merge layout shows on the two that are not square.
    @Test func picturesMatchUpstream() throws {
        let golden = try MistralFixture.golden()
        let model = try Self.loaded()
        try model.loadPictureTower(from: MistralFixture.directory)
        #expect(model.pictureTowerIsLoaded)
        #expect(model.pictureLayout.unit == 28)
        for picture in golden.pictures {
            let out = try model.embedPictures(Self.pictureValues(height: picture.height, width: picture.width))
            eval(out)
            #expect(out.shape == [1, 16])
            #expect(MistralFixture.gap(out.asArray(Float.self), picture.vector) < 2e-4)
        }
    }

    /// One snapshot, two precisions: the text tower's projections and token table
    /// quantized, everything else as it was. Each layer is quantized when the file
    /// carries its scales, which is what lets the picture tower load in full.
    @Test func aQuantizedTextTowerLoadsBesideAFullPictureTower() throws {
        let golden = try MistralFixture.golden()
        let directory = FileManager.default.temporaryDirectory
            .appending(path: "mistral-contrastive-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        var config = try #require(try JSONSerialization.jsonObject(
            with: Data(contentsOf: MistralFixture.directory.appending(path: "config.json"))) as? [String: Any])
        config["quantization"] = ["group_size": 32, "bits": 8]
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appending(path: "config.json"))

        var weights: [String: MLXArray] = [:]
        let suffixes = ["q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
                        "gate_proj.weight", "up_proj.weight", "down_proj.weight", "embed_tokens.weight"]
        for (key, value) in try loadArrays(url: MistralFixture.directory.appending(path: "model.safetensors")) {
            guard key.hasPrefix("text_model."), suffixes.contains(where: key.hasSuffix) else {
                weights[key] = value
                continue
            }
            let (quantizedWeight, scales, biases) = quantized(value, groupSize: 32, bits: 8)
            let stem = String(key.dropLast("weight".count))
            weights[stem + "weight"] = quantizedWeight
            weights[stem + "scales"] = scales
            weights[stem + "biases"] = biases
        }
        try save(arrays: weights, url: directory.appending(path: "model.safetensors"))

        let model = try Self.loaded(from: directory)
        let vectors = Self.embed(model, golden.text.rows, pad: golden.text.pad, width: golden.text.width)
        for (ours, theirs) in zip(vectors, golden.text.vectors) {
            let cosine = zip(ours, theirs).map(*).reduce(0, +)
            #expect(cosine > 0.99)
        }
        try model.loadPictureTower(from: directory)
        let picture = golden.pictures[0]
        let out = try model.embedPictures(Self.pictureValues(height: picture.height, width: picture.width))
        eval(out)
        #expect(MistralFixture.gap(out.asArray(Float.self), picture.vector) < 2e-4)
    }
}
