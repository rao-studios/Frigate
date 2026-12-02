//
//  PicturePreprocessingTests.swift
//  FrigateTests
//
//  WHAT: A picture's bytes made into the picture tower's input — the size rule, OpenCV's
//        INTER_AREA resize on every path it has, the mean and deviation — held to what
//        upstream's image_transforms.py produced with cv2.
//  HOW:  Fixtures/mistral-contrastive/resize-<n>.f32 are upstream's `keep_ratio`
//        transform at 28 px on pictures both sides build from one formula
//        (scripts/embedders/make_mistral_goldens.py). Plain arrays; no MLX, no network.
//

import Foundation
@testable import mlx_embeddings
import Testing

@Suite("Picture preprocessing")
struct PicturePreprocessingTests {

    /// (7x + 13y + 29c + (x·y mod 31)) mod 256: the picture the fixture's script made.
    static func picture(width: Int, height: Int) throws -> PicturePixels {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(width * height * 3)
        for y in 0..<height {
            for x in 0..<width {
                for c in 0..<3 {
                    bytes.append(UInt8((7 * x + 13 * y + 29 * c + (x * y) % 31) % 256))
                }
            }
        }
        return try #require(PicturePixels(width: width, height: height, rgb: bytes))
    }

    @Test func theBytesMustFitTheSize() {
        #expect(PicturePixels(width: 2, height: 2, rgb: [UInt8](repeating: 0, count: 12)) != nil)
        #expect(PicturePixels(width: 2, height: 2, rgb: [UInt8](repeating: 0, count: 11)) == nil)
        #expect(PicturePixels(width: 0, height: 2, rgb: []) == nil)
    }

    /// The longest side to 448, each side up to a multiple of 28, ties to even as
    /// Python's `round` gives them: 896 × 57 halves to 28.5, which is 28, not 29.
    @Test func theSizeRuleIsUpstreams() throws {
        for size in try MistralFixture.golden().sizes {
            let target = PicturePreprocessing.size(width: size.width, height: size.height)
            #expect(target.width == size.toWidth && target.height == size.toHeight,
                    "\(size.width) × \(size.height)")
        }
    }

    /// Both sides shrinking, a whole-number shrink, both growing, and one of each:
    /// OpenCV runs a different filter when either side grows.
    @Test func theResizeIsOpenCVsOnEveryPath() throws {
        for item in try MistralFixture.golden().resize {
            var layout = PicturePreprocessing.Layout.mistralContrastive
            layout.longestSide = item.longest
            let prepared = PicturePreprocessing.prepare(
                try Self.picture(width: item.width, height: item.height), layout: layout)
            #expect(prepared.width == item.toWidth && prepared.height == item.toHeight, "\(item.what)")

            let data = try Data(contentsOf: MistralFixture.directory.appending(path: item.file))
            let expected = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            #expect(expected.count == prepared.values.count, "\(item.what)")
            #expect(MistralFixture.gap(prepared.values, expected) < 2e-5, "\(item.what)")
        }
    }

    @Test func aPictureAlreadyTheRightSizeIsOnlyNormalised() throws {
        let picture = try Self.picture(width: 28, height: 28)
        var layout = PicturePreprocessing.Layout.mistralContrastive
        layout.longestSide = 28
        let prepared = PicturePreprocessing.prepare(picture, layout: layout)
        let first = (Float(picture.rgb[0]) / 255 - layout.mean[0]) / layout.deviation[0]
        #expect(prepared.values[0] == first)
        #expect(prepared.values.count == 28 * 28 * 3)
    }

    /// Only what is implemented is accepted: another transform would give vectors the
    /// tower was not asked for under the same name.
    @Test func aSnapshotAskingForAnotherTransformIsRefused() throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(path: "picture-layout-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appending(path: "preprocessor_config.json")

        #expect(try PicturePreprocessing.Layout.read(from: directory, unit: 28) == .mistralContrastive)

        try Data(#"{"size": 336, "transform": "keep_ratio", "use_cv2_resize": true}"#.utf8).write(to: file)
        #expect(try PicturePreprocessing.Layout.read(from: directory, unit: 28).longestSide == 336)

        try Data(#"{"size": 448, "transform": "center_crop"}"#.utf8).write(to: file)
        #expect(throws: (any Error).self) { _ = try PicturePreprocessing.Layout.read(from: directory, unit: 28) }

        try Data(#"{"size": 448, "transform": "keep_ratio", "use_cv2_resize": false}"#.utf8).write(to: file)
        #expect(throws: (any Error).self) { _ = try PicturePreprocessing.Layout.read(from: directory, unit: 28) }
    }
}
