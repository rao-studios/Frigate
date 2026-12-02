// Embeds a JSONL file through FrigateEmbedder — the path Thread takes — and writes raw
// little-endian float32 rows.
//   embedprobe <spec> <query|document> <in.jsonl> <out.f32> [--dim N] [--max-tokens N]
//   embedprobe <spec> picture <in.jsonl> <out.f32>
// <spec> is what Profile.resolve takes: org/repo, org/repo@sha, or a directory.
// Text lines are {"text": ...}. Picture lines are {"path": ..., "width": W, "height": H},
// the file at `path` holding W × H × 3 bytes of RGB (st_embed_pictures.py writes them, so
// both sides embed the same decoded pixels).
// The last stderr line is the memory the run held: MLX's active and peak bytes and the
// process's physical footprint.
import Darwin
import Foundation
import Frigate
import MLX

/// Splits `--name N` options from the positional arguments.
func parse(_ raw: [String]) -> (positional: [String], options: [String: Int]) {
    var positional: [String] = []
    var options: [String: Int] = [:]
    var i = 0
    while i < raw.count {
        if raw[i].hasPrefix("--"), i + 1 < raw.count, let value = Int(raw[i + 1]) {
            options[raw[i]] = value
            i += 2
        } else {
            positional.append(raw[i])
            i += 1
        }
    }
    return (positional, options)
}

/// The process's physical footprint: what Activity Monitor calls Memory.
func footprint() -> Int {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return result == KERN_SUCCESS ? Int(info.phys_footprint) : 0
}

func note(_ text: String) {
    FileHandle.standardError.write(Data((text + "\n").utf8))
}

let (args, options) = parse(Array(CommandLine.arguments.dropFirst()))
let dim = options["--dim"]
let maxTokens = options["--max-tokens"]
let role = args.count == 4 ? FrigateEmbedder.Role(rawValue: args[1]) : nil
guard args.count == 4, role != nil || args[1] == "picture" else {
    note("usage: embedprobe <spec> <query|document|picture> <in.jsonl> <out.f32> [--dim N] [--max-tokens N]")
    exit(2)
}
var profile = FrigateEmbedder.Profile.resolve(args[0])
if let dim { profile.outputDimension = dim }
if let maxTokens { profile.maxTokens = maxTokens }
let embedder = FrigateEmbedder(profile: profile)

let lines: [[String: Any]] = try String(contentsOfFile: args[2], encoding: .utf8)
    .split(separator: "\n", omittingEmptySubsequences: true)
    .map { try! JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
FileManager.default.createFile(atPath: args[3], contents: nil)
let out = try FileHandle(forWritingTo: URL(fileURLWithPath: args[3]))
let chunk = role == nil ? 16 : 64
var done = 0
var width = 0
var peakFootprint = 0
let start = Date()
while done < lines.count {
    let slice = Array(lines[done..<min(done + chunk, lines.count)])
    let vectors: [[Float]]
    if let role {
        vectors = try await embedder.embed(slice.map { $0["text"] as! String }, role: role)
    } else {
        let pictures = try slice.map { line -> PicturePixels in
            let bytes = try Data(contentsOf: URL(fileURLWithPath: line["path"] as! String))
            guard let picture = PicturePixels(
                width: line["width"] as! Int, height: line["height"] as! Int, rgb: [UInt8](bytes))
            else { fatalError("\(line["path"]!) is not width × height × 3 bytes") }
            return picture
        }
        vectors = try await embedder.embed(pictures: pictures)
    }
    width = vectors.first?.count ?? width
    var flat = vectors.flatMap { $0 }
    out.write(Data(bytes: &flat, count: flat.count * MemoryLayout<Float>.size))
    done += slice.count
    peakFootprint = max(peakFootprint, footprint())
    if done % 1024 < chunk || done == lines.count {
        let rate = Double(done) / Date().timeIntervalSince(start)
        note("\(done)/\(lines.count) dim=\(width) \(String(format: "%.1f", rate))/s")
    }
}
try out.close()
let status = embedder.status
print("dim=\(width) rows=\(lines.count) status=\(status.phase.rawValue) space=\(status.vectorSpace)")
note("memory: active=\(MLX.Memory.activeMemory) peak=\(MLX.Memory.peakMemory) footprint=\(footprint()) peak_footprint=\(peakFootprint) seconds=\(String(format: "%.1f", Date().timeIntervalSince(start)))")
