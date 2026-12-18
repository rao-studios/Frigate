//
//  TekkenTokenizer.swift
//  Frigate
//
//  Tekken tokenizer for Mistral 5 / NemoChonk models.
//  Reads tekken.json (not tokenizer.json): a regex pre-tokenization pattern
//  plus a flat vocab of {rank, token_bytes, token_str} entries and a separate
//  special_tokens list. No BPE merge loop — each regex segment is matched
//  greedily against the vocab by raw bytes (longest match first).
//

import Foundation
import Hub

/// A Tiktoken-style BPE tokenizer with pattern-based pre-tokenization and
/// flat vocab lookup, reading Mistral's `tekken.json` format.
///
/// Tekken uses a single regex-split + greedy byte-level vocab lookup rather
/// than a merge loop. The vocabulary is a flat array of
/// `{rank, token_bytes, token_str}` entries; `token_bytes` is base64-encoded
/// raw bytes and `token_str` is the UTF-8 display string (null when the bytes
/// are not valid UTF-8). Special tokens live in a separate list and occupy
/// the first `numSpecialTokens` token IDs; regular vocab entries are offset
/// by that count.
public final class TekkenTokenizer: PreTrainedTokenizerModel, @unchecked Sendable {
    /// Upper bound on token byte length when greedy-matching. The longest
    /// real token is 1024 bytes (a whitespace run); 128 covers all text
    /// tokens and keeps the inner loop tight.
    private static let maxMatchBytes = 128

    private let pattern: NSRegularExpression
    private let numSpecialTokens: Int

    /// Special token strings sorted longest-first for greedy pre-regex matching.
    /// The Tekken regex splits on words/punctuation/whitespace with no special-token
    /// alternative, so `[INST]` would otherwise be split into `[` + `INST` + `]`
    /// before the vocab lookup ever sees it. Special tokens must be extracted first.
    private let specialTokenStrings: [String]

    /// Raw token bytes → token ID. Used for greedy byte-level matching.
    private let bytesToId: [Data: Int]
    /// Token ID → display string. Null-token_str entries get a synthetic
    /// private-use-area key so every ID round-trips through the string-based
    /// `TokenizingModel` interface.
    private let idToString: [Int: String]
    /// Display string → token ID.
    private let stringToId: [String: Int]

    public let bosToken: String?
    public let bosTokenId: Int?
    public let eosToken: String?
    public let eosTokenId: Int?
    public let unknownToken: String?
    public let unknownTokenId: Int?
    public let fuseUnknownTokens: Bool = false

    /// Builds the synthetic string key for a vocab entry whose bytes are not
    /// valid UTF-8 (token_str is null). Uses a private-use-area prefix so the
    /// key can never collide with real text.
    private static func syntheticKey(for bytes: Data) -> String {
        let hex = bytes.map { String(format: "%02x", $0) }.joined()
        return "\u{E000}tekken:\(hex)"
    }

    public required init(
        tokenizerConfig: Config,
        tokenizerData: Config,
        addedTokens: [String: Int]
    ) throws {
        // tekken.json top-level structure:
        //   config: { pattern, num_vocab_tokens, default_num_special_tokens, version }
        //   vocab: [{rank, token_bytes, token_str}]
        //   special_tokens: [{rank, token_str, is_control}]
        guard let patternString = tokenizerData["config"]["pattern"].string() else {
            throw TokenizerError.malformedVocab
        }
        guard let vocabArray = tokenizerData["vocab"].array() else {
            throw TokenizerError.malformedVocab
        }
        guard let specialArray = tokenizerData["special_tokens"].array() else {
            throw TokenizerError.malformedVocab
        }

        self.numSpecialTokens = tokenizerData["config"]["default_num_special_tokens"].integer()
            ?? specialArray.count

        do {
            self.pattern = try NSRegularExpression(pattern: patternString, options: [])
        } catch {
            throw TokenizerError.invalidRegex(pattern: patternString, underlyingError: error)
        }

        var bytesToId = [Data: Int](minimumCapacity: vocabArray.count + specialArray.count)
        var idToString = [Int: String](minimumCapacity: vocabArray.count + specialArray.count)
        var stringToId = [String: Int](minimumCapacity: vocabArray.count + specialArray.count)

        // Special tokens occupy IDs [0, numSpecialTokens).
        var specialStrings: [String] = []
        for entry in specialArray {
            guard let rank = entry["rank"].integer(),
                  let tokenStr = entry["token_str"].string()
            else { continue }
            let id = rank
            let bytes = Data(tokenStr.utf8)
            bytesToId[bytes] = id
            idToString[id] = tokenStr
            stringToId[tokenStr] = id
            specialStrings.append(tokenStr)
        }

        // Regular vocab entries occupy IDs [numSpecialTokens, ...).
        for entry in vocabArray {
            guard let rank = entry["rank"].integer(),
                  let tokenBytesB64 = entry["token_bytes"].string(),
                  let bytes = Data(base64Encoded: tokenBytesB64)
            else { continue }
            let id = rank + numSpecialTokens
            let key: String
            if let tokenStr = entry["token_str"].string() {
                key = tokenStr
            } else {
                key = Self.syntheticKey(for: bytes)
            }
            // Prefer the first entry wins on byte collision (shouldn't happen).
            if bytesToId[bytes] == nil {
                bytesToId[bytes] = id
            }
            idToString[id] = key
            if stringToId[key] == nil {
                stringToId[key] = id
            }
        }

        // Merge any addedTokens from tokenizer_config.json on top.
        for (token, id) in addedTokens {
            stringToId[token] = id
            idToString[id] = token
            bytesToId[Data(token.utf8)] = id
            if !specialStrings.contains(token) {
                specialStrings.append(token)
            }
        }

        // Longest-first so greedy matching prefers `[AVAILABLE_TOOLS]` over `[`.
        self.specialTokenStrings = specialStrings.sorted { $0.count > $1.count }

        self.bytesToId = bytesToId
        self.idToString = idToString
        self.stringToId = stringToId

        // Resolve special token strings/IDs from tokenizer_config.json.
        self.unknownToken = TokenizerModel.unknownToken(from: tokenizerConfig)
        self.unknownTokenId = unknownToken.flatMap { stringToId[$0] }

        self.bosToken = addedTokenAsString(tokenizerConfig.bosToken)
        self.bosTokenId = bosToken.flatMap { stringToId[$0] }

        self.eosToken = addedTokenAsString(tokenizerConfig.eosToken)
        self.eosTokenId = eosToken.flatMap { stringToId[$0] }
    }

    // MARK: - TokenizingModel

    public func convertTokenToId(_ token: String) -> Int? {
        stringToId[token] ?? unknownTokenId
    }

    public func convertIdToToken(_ id: Int) -> String? {
        idToString[id]
    }

    /// Tokenizes text by first extracting special tokens (longest-match at each
    /// position), then splitting the remaining spans on the Tekken regex pattern
    /// and greedy longest-match against the vocab by raw UTF-8 bytes.
    ///
    /// Special tokens must be extracted before the regex runs: the pattern splits
    /// on words/punctuation/whitespace with no special-token alternative, so
    /// `[INST]` would otherwise be shredded into `[` + `INST` + `]` subwords.
    public func tokenize(text: String) -> [String] {
        var tokens: [String] = []
        var spanStart = text.startIndex
        var pos = text.startIndex

        while pos < text.endIndex {
            // Try to match a special token at the current position (longest first).
            var matchedSpecial: String?
            for special in specialTokenStrings {
                if text[pos...].hasPrefix(special) {
                    matchedSpecial = special
                    break
                }
            }

            if let special = matchedSpecial {
                // Flush the preceding non-special span through the regex path.
                if spanStart < pos {
                    tokenizeRegexSpan(String(text[spanStart..<pos]), into: &tokens)
                }
                tokens.append(special)
                pos = text.index(pos, offsetBy: special.count)
                spanStart = pos
            } else {
                pos = text.index(after: pos)
            }
        }

        if spanStart < text.endIndex {
            tokenizeRegexSpan(String(text[spanStart...]), into: &tokens)
        }
        return tokens
    }

    /// Applies the Tekken regex pattern to a span known to contain no special
    /// tokens, then greedy-matches each segment against the vocab.
    private func tokenizeRegexSpan(_ text: String, into tokens: inout [String]) {
        let range = NSRange(text.startIndex..., in: text)
        var segments: [String] = []
        var lastEnd = text.startIndex
        pattern.enumerateMatches(in: text, options: [], range: range) { match, _, _ in
            guard let match, let r = Range(match.range, in: text) else { return }
            if r.lowerBound > lastEnd {
                segments.append(String(text[lastEnd..<r.lowerBound]))
            }
            segments.append(String(text[r]))
            lastEnd = r.upperBound
        }
        if lastEnd < text.endIndex {
            segments.append(String(text[lastEnd...]))
        }

        for segment in segments {
            // Fast path: the whole segment is a single token.
            if let id = stringToId[segment], let key = idToString[id] {
                tokens.append(key)
                continue
            }
            tokenizeSegment(segment, into: &tokens)
        }
    }

    /// Greedy longest-match tokenization of one regex segment by raw bytes.
    private func tokenizeSegment(_ segment: String, into tokens: inout [String]) {
        let bytes = Array(segment.utf8)
        var pos = 0
        while pos < bytes.count {
            let maxLen = min(Self.maxMatchBytes, bytes.count - pos)
            var matched = false
            var len = maxLen
            while len > 0 {
                let slice = Data(bytes[pos..<(pos + len)])
                if let id = bytesToId[slice], let key = idToString[id] {
                    tokens.append(key)
                    pos += len
                    matched = true
                    break
                }
                len -= 1
            }
            if !matched {
                // No vocab entry matches even a single byte — emit unknown.
                if let unknownToken {
                    tokens.append(unknownToken)
                }
                pos += 1
            }
        }
    }
}
