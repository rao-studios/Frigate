import Foundation
import MLX
import mlx_embeddings

/// A picture as plain RGB bytes. See `mlx_embeddings.PicturePixels`.
public typealias PicturePixels = mlx_embeddings.PicturePixels

extension FrigateEmbedder {

    /// Pictures per model call. A 448 × 448 picture is 1,024 patches through 24 layers.
    static let maxPicturesPerBatch: Int =
        ProcessInfo.processInfo.environment["FRIGATE_MAX_PICTURE_BATCH"].flatMap(Int.init) ?? 4

    /// L2-normalised vectors for pictures, in the space this model's text vectors are
    /// in: a caption and its picture land near each other.
    ///
    /// The picture tower is read from the model's snapshot the first time this is
    /// called and stays loaded; a host that only embeds text never holds it. Throws
    /// `EmbedderFailure.noPictureTower` for a text-only model.
    public func embed(pictures: [PicturePixels]) async throws -> [[Float]] {
        guard !pictures.isEmpty else { return [] }
        let container = try await loadedContainer()
        guard let snapshot else { throw EmbedderFailure.noPictureTower(model: profile.model) }
        let name = profile.model

        let layout = try await container.perform { model, _ in
            guard let model = model as? any PictureEmbeddingModel else {
                throw EmbedderFailure.noPictureTower(model: name)
            }
            try model.loadPictureTower(from: snapshot)
            return model.pictureLayout
        }

        // Resized here, outside the model lock. Pictures of one size batch together:
        // the tower takes any size whole, so nothing is padded.
        let prepared = pictures.map { PicturePreprocessing.prepare($0, layout: layout) }
        var sizes: [[Int]: [Int]] = [:]
        for (index, picture) in prepared.enumerated() {
            sizes[[picture.height, picture.width], default: []].append(index)
        }

        var embeddings = [[Float]](repeating: [], count: pictures.count)
        for (size, indices) in sizes.sorted(by: { $0.value[0] < $1.value[0] }) {
            for start in stride(from: 0, to: indices.count, by: Self.maxPicturesPerBatch) {
                let batch = Array(indices[start..<min(start + Self.maxPicturesPerBatch, indices.count)])
                let values = batch.flatMap { prepared[$0].values }
                let shape = [batch.count, size[0], size[1], 3]
                let rows = try await container.perform { model, _ in
                    try Self.runPictures(values, shape: shape, model: model)
                }
                for (index, row) in zip(batch, rows) { embeddings[index] = row }
            }
        }
        clearCacheIfDue()
        return embeddings
    }

    private static func runPictures(
        _ values: [Float], shape: [Int], model: any mlx_embeddings.EmbeddingModel
    ) throws -> [[Float]] {
        guard let model = model as? any PictureEmbeddingModel else { return [] }
        let embeddings = try model.embedPictures(MLXArray(values, shape)).asType(.float32)
        MLX.eval(embeddings)
        let (rows, dimension) = (embeddings.shape[0], embeddings.shape[1])
        let flat = embeddings.asArray(Float.self)
        guard flat.allSatisfy(\.isFinite) else {
            throw EmbedderFailure.nonFinite(rows: rows)
        }
        return (0..<rows).map { Array(flat[$0 * dimension ..< ($0 + 1) * dimension]) }
    }
}
