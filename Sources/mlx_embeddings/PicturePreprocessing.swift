import Foundation

/// A picture's bytes made into what `mistral_contrastive`'s picture tower was trained on:
/// bytes to 0…1, the longest side scaled to `longestSide` with both sides then rounded
/// up to a multiple of `unit`, OpenCV's `INTER_AREA` resize, CLIP's mean and deviation.
///
/// Plain Swift on float arrays, no image framework: the resize is OpenCV's own
/// arithmetic in OpenCV's own order, so a picture's vector does not depend on the
/// platform's scaler. `PicturePreprocessingTests` holds it to values cv2 produced.
public enum PicturePreprocessing {

  public struct Layout: Sendable, Equatable {
    /// The longest side after scaling, before the round-up.
    public var longestSide: Int
    /// Both sides are multiples of this: the patch size times the merge size.
    public var unit: Int
    public var mean: [Float]
    public var deviation: [Float]

    public init(longestSide: Int, unit: Int, mean: [Float], deviation: [Float]) {
      self.longestSide = longestSide
      self.unit = unit
      self.mean = mean
      self.deviation = deviation
    }

    /// mistralai/Mistral-Multimodal-Embed-1B as published: `keep_ratio` at 448, 14 px
    /// patches merged 2×2, and the mean and deviation its image_transforms.py names.
    public static let mistralContrastive = Layout(
      longestSide: 448, unit: 28,
      mean: [0.48145466, 0.4578275, 0.40821073],
      deviation: [0.26862954, 0.26130258, 0.27577711])

    /// The layout a snapshot's `preprocessor_config.json` asks for. Only `keep_ratio`
    /// with the area resize is implemented, so anything else is refused, not approximated.
    static func read(from directory: URL, unit: Int) throws -> Layout {
      struct File: Decodable {
        var size: Int?
        var transform: String?
        var useCV2Resize: Bool?
        enum CodingKeys: String, CodingKey {
          case size, transform
          case useCV2Resize = "use_cv2_resize"
        }
      }
      var layout = Layout.mistralContrastive
      layout.unit = unit
      let url = directory.appending(component: "preprocessor_config.json")
      guard let data = try? Data(contentsOf: url) else { return layout }
      let file = try JSONDecoder().decode(File.self, from: data)
      if let transform = file.transform, transform != "keep_ratio" {
        throw EmbedderError(message: "picture transform '\(transform)' is not supported (keep_ratio is)")
      }
      if file.useCV2Resize == false {
        throw EmbedderError(message: "a bicubic picture resize is not supported (the area resize is)")
      }
      if let size = file.size { layout.longestSide = size }
      return layout
    }
  }

  /// Pixels ready for the tower: `height * width * 3` floats, rows top to bottom,
  /// channels last.
  public struct Prepared: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let values: [Float]
  }

  /// The size a `width × height` picture is resized to: the longest side to
  /// `longestSide` (ties rounded to even, as Python's `round` does), then each side up
  /// to the next multiple of `unit`.
  public static func size(width: Int, height: Int, layout: Layout = .mistralContrastive)
    -> (width: Int, height: Int)
  {
    let scale = Double(layout.longestSide) / Double(max(width, height))
    func side(_ length: Int) -> Int {
      let scaled = max(Int((Double(length) * scale).rounded(.toNearestOrEven)), 1)
      return ((scaled - 1) / layout.unit + 1) * layout.unit
    }
    return (side(width), side(height))
  }

  public static func prepare(_ picture: PicturePixels, layout: Layout = .mistralContrastive)
    -> Prepared
  {
    let target = size(width: picture.width, height: picture.height, layout: layout)
    var values = resizeArea(
      picture.rgb.map { Float($0) / 255 }, width: picture.width, height: picture.height,
      channels: 3, toWidth: target.width, toHeight: target.height)
    values.withUnsafeMutableBufferPointer { buffer in
      for index in buffer.indices {
        let channel = index % 3
        buffer[index] = (buffer[index] - layout.mean[channel]) / layout.deviation[channel]
      }
    }
    return Prepared(width: target.width, height: target.height, values: values)
  }

  // MARK: - OpenCV's INTER_AREA on float32

  /// `cv2.resize(source, (toWidth, toHeight), interpolation=cv2.INTER_AREA)` for a
  /// float32 image stored rows first, channels last.
  ///
  /// OpenCV has two behaviours under this one name. When neither side grows, each
  /// output pixel is the area-weighted mean of the source pixels it covers. When either
  /// side grows, *both* sides are resized with a two-tap linear filter whose weights
  /// come from the same area rule. Both are reproduced here, with float32 sums taken in
  /// OpenCV's order.
  static func resizeArea(
    _ source: [Float], width: Int, height: Int, channels: Int, toWidth: Int, toHeight: Int
  ) -> [Float] {
    precondition(source.count == width * height * channels)
    if width == toWidth && height == toHeight { return source }
    let inverseX = Double(toWidth) / Double(width)
    let inverseY = Double(toHeight) / Double(height)
    let scaleX = 1.0 / inverseX
    let scaleY = 1.0 / inverseY

    if scaleX >= 1 && scaleY >= 1 {
      return shrink(
        source, width: width, channels: channels, toWidth: toWidth, toHeight: toHeight,
        columns: areaTaps(source: width, target: toWidth, scale: scaleX),
        rows: areaTaps(source: height, target: toHeight, scale: scaleY))
    }
    return stretch(
      source, width: width, height: height, channels: channels, toWidth: toWidth, toHeight: toHeight,
      columns: linearTaps(source: width, target: toWidth, scale: scaleX, inverse: inverseX),
      rows: linearTaps(source: height, target: toHeight, scale: scaleY, inverse: inverseY))
  }

  /// One source index's share of one output index.
  struct AreaTap {
    let target: Int
    let source: Int
    let weight: Float
  }

  /// OpenCV's `computeResizeAreaTab`: output index `d` covers the source span
  /// `[d * scale, (d + 1) * scale)`; whole source pixels inside it weigh `1 / span`,
  /// the partly covered pixel at each end weighs its covered fraction.
  static func areaTaps(source: Int, target: Int, scale: Double) -> [AreaTap] {
    var taps: [AreaTap] = []
    taps.reserveCapacity(source * 2)
    for d in 0..<target {
      let start = Double(d) * scale
      let end = start + scale
      let span = min(scale, Double(source) - start)
      var first = Int(start.rounded(.up))
      var last = Int(end.rounded(.down))
      last = min(last, source - 1)
      first = min(first, last)
      if Double(first) - start > 1e-3 {
        taps.append(AreaTap(target: d, source: first - 1, weight: Float((Double(first) - start) / span)))
      }
      for s in first..<last {
        taps.append(AreaTap(target: d, source: s, weight: Float(1.0 / span)))
      }
      if end - Double(last) > 1e-3 {
        taps.append(AreaTap(
          target: d, source: last,
          weight: Float(min(min(end - Double(last), 1.0), span) / span)))
      }
    }
    return taps
  }

  private static func shrink(
    _ source: [Float], width: Int, channels: Int, toWidth: Int, toHeight: Int,
    columns: [AreaTap], rows: [AreaTap]
  ) -> [Float] {
    let rowLength = toWidth * channels
    var result = [Float](repeating: 0, count: toHeight * rowLength)
    var row = [Float](repeating: 0, count: rowLength)
    var started = [Bool](repeating: false, count: toHeight)
    source.withUnsafeBufferPointer { pixels in
      for tap in rows {
        for index in 0..<rowLength { row[index] = 0 }
        let base = tap.source * width * channels
        for column in columns {
          let from = base + column.source * channels
          let to = column.target * channels
          for channel in 0..<channels {
            row[to + channel] += pixels[from + channel] * column.weight
          }
        }
        let out = tap.target * rowLength
        if started[tap.target] {
          for index in 0..<rowLength { result[out + index] += tap.weight * row[index] }
        } else {
          for index in 0..<rowLength { result[out + index] = tap.weight * row[index] }
          started[tap.target] = true
        }
      }
    }
    return result
  }

  /// The two source indices one output index mixes, and their weights.
  struct LinearTap {
    let first: Int
    let second: Int
    let firstWeight: Float
    let secondWeight: Float
  }

  /// OpenCV's area-mode linear table: the output index's left neighbour is
  /// `floor(d * scale)`, and the right one's weight is the fraction of the output pixel
  /// that lies past it.
  static func linearTaps(source: Int, target: Int, scale: Double, inverse: Double) -> [LinearTap] {
    (0..<target).map { d in
      var index = Int((Double(d) * scale).rounded(.down))
      var fraction = Float(Double(d + 1) - Double(index + 1) * inverse)
      fraction = fraction <= 0 ? 0 : fraction - fraction.rounded(.down)
      if index >= source - 1 {
        index = source - 1
        fraction = 0
      }
      return LinearTap(
        first: index, second: min(index + 1, source - 1),
        firstWeight: 1 - fraction, secondWeight: fraction)
    }
  }

  private static func stretch(
    _ source: [Float], width: Int, height: Int, channels: Int, toWidth: Int, toHeight: Int,
    columns: [LinearTap], rows: [LinearTap]
  ) -> [Float] {
    let rowLength = toWidth * channels
    // Every source row resized across, then each output row mixed from two of them.
    var across = [Float](repeating: 0, count: height * rowLength)
    source.withUnsafeBufferPointer { pixels in
      for y in 0..<height {
        let base = y * width * channels
        let out = y * rowLength
        for (x, tap) in columns.enumerated() {
          let first = base + tap.first * channels
          let second = base + tap.second * channels
          for channel in 0..<channels {
            across[out + x * channels + channel] =
              tap.secondWeight == 0 && tap.first == tap.second
              ? pixels[first + channel]
              : pixels[first + channel] * tap.firstWeight + pixels[second + channel] * tap.secondWeight
          }
        }
      }
    }
    var result = [Float](repeating: 0, count: toHeight * rowLength)
    for (y, tap) in rows.enumerated() {
      let first = tap.first * rowLength
      let second = tap.second * rowLength
      let out = y * rowLength
      for index in 0..<rowLength {
        result[out + index] = across[first + index] * tap.firstWeight + across[second + index] * tap.secondWeight
      }
    }
    return result
  }
}
