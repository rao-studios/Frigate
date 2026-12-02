import Foundation
import MLX

/// A picture as plain bytes: rows top to bottom, three bytes a pixel (red, green, blue),
/// no padding between rows. How it was decoded is the caller's business, so the same
/// bytes give the same vector on every platform.
public struct PicturePixels: Sendable, Equatable {
  public let width: Int
  public let height: Int
  public let rgb: [UInt8]

  /// Nil when the sides are not positive or `rgb` is not `width * height * 3` long.
  public init?(width: Int, height: Int, rgb: [UInt8]) {
    guard width > 0, height > 0, rgb.count == width * height * 3 else { return nil }
    self.width = width
    self.height = height
    self.rgb = rgb
  }
}

/// An embedding model with a second tower that writes pictures into the space its text
/// vectors are in. The tower is read from the model's own snapshot when first asked for.
public protocol PictureEmbeddingModel: EmbeddingModel {
  /// True once the picture tower's weights are in memory.
  var pictureTowerIsLoaded: Bool { get }

  /// Reads the picture tower from the snapshot the text tower came from. A second call
  /// does nothing.
  func loadPictureTower(from modelDirectory: URL) throws

  /// How this model wants its pixels. Read from the snapshot by `loadPictureTower`.
  var pictureLayout: PicturePreprocessing.Layout { get }

  /// `pixels`: `[batch, height, width, 3]` as `PicturePreprocessing.prepare` writes
  /// them, every picture the same size. Returns `[batch, dimension]`, unit length,
  /// float32. Throws when the tower is not loaded.
  func embedPictures(_ pixels: MLXArray) throws -> MLXArray
}
