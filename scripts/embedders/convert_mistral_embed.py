#!/usr/bin/env python3
"""
WHAT: Build the MLX snapshot of Mistral Multimodal Embed that Frigate's embedder
      downloads — `rao-studios/Mistral-Multimodal-Embed-1B-mlx-<precision>` — from the
      pinned upstream revision.
IN:   `mistralai/Mistral-Multimodal-Embed-1B` @ UPSTREAM_REVISION (fetched with
      huggingface_hub, or a local snapshot via --source), a precision (bf16 | 4bit |
      5bit | 6bit | 8bit), an output directory.
OUT:  A folder ready for `hf upload`: model.safetensors, config.json (auto_map removed;
      `quantization` added when quantized), preprocessor_config.json and
      processor_config.json (auto_map removed), the tokenizer files, LICENSE.txt (the
      upstream LICENSE, verbatim), NOTICE.txt (Rao Studios' modification statement,
      Apache-2.0 §4(b)) and a README model card. Measurements go on the card with
      --parity, --pictures, --versus and --machine.
PIN:  Every upstream tensor is kept under its upstream name: the text tower, the
      picture tower, the video encoder Frigate does not run, and logit_scale. Only the
      text tower's projections and token table are quantized (affine, group 64); its
      norms and text_projection, and everything outside it, stay as published
      (bfloat16, the patch convolution in PyTorch's layout). One global quantization
      block; Frigate's loader quantizes a layer when the file carries its `.scales`.
      No Python model code is copied: Frigate carries its own implementation.

  python3 convert_mistral_embed.py --precision 8bit --out build/Mistral-Multimodal-Embed-1B-mlx-8bit
"""
import argparse, hashlib, json, pathlib, shutil, sys

UPSTREAM = "mistralai/Mistral-Multimodal-Embed-1B"
UPSTREAM_REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
GROUP_SIZE = 64

COPIED = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
CONFIGS = ["config.json", "preprocessor_config.json", "processor_config.json"]
QUANTIZED_SUFFIXES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "gate_proj.weight", "up_proj.weight", "down_proj.weight", "embed_tokens.weight",
)

NOTICE = """Mistral Multimodal Embed 1B (MLX conversion)

This repository redistributes Mistral Multimodal Embed 1B, by Mistral AI, converted for
Apple's MLX framework. The model is licensed under the Apache License, Version 2.0; a
copy is in LICENSE.txt.

Source: https://huggingface.co/{upstream} at revision {revision}.

============================================================
= Modifications by Rao Studios                              =
============================================================
Changes: {changes}
The conversion script is `scripts/embedders/convert_mistral_embed.py` in
https://github.com/rao-studios/Frigate (sha256 {script_sha}).
This is an unofficial conversion, not affiliated with or endorsed by Mistral AI.
"""


def fetch_source(source):
    if source:
        return pathlib.Path(source)
    from huggingface_hub import snapshot_download
    return pathlib.Path(snapshot_download(
        UPSTREAM, revision=UPSTREAM_REVISION,
        allow_patterns=["*.safetensors", "*.json", "LICENSE"]))


def resolve(src, name):
    """The upstream file, from the snapshot or, for a file a transformers cache never
    fetched, straight from the pinned revision."""
    local = src / name
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download
    return pathlib.Path(hf_hub_download(UPSTREAM, name, revision=UPSTREAM_REVISION))


def strip_auto_map(value):
    if isinstance(value, dict):
        return {k: strip_auto_map(v) for k, v in value.items() if k != "auto_map"}
    return value


def convert_weights(src, out, bits):
    if bits is None:
        shutil.copyfile(resolve(src, "model.safetensors"), out / "model.safetensors")
        return ("none to the weights — model.safetensors is the upstream file, byte for byte; "
                "`auto_map` removed from the configs; no Python model code copied")
    import mlx.core as mx
    weights = mx.load(str(resolve(src, "model.safetensors")))
    converted, quantized = {}, 0
    for key, value in weights.items():
        if key.startswith("text_model.") and value.ndim == 2 and key.endswith(QUANTIZED_SUFFIXES):
            wq, scales, biases = mx.quantize(value, group_size=GROUP_SIZE, bits=bits)
            stem = key[: -len("weight")]
            converted[stem + "weight"] = wq
            converted[stem + "scales"] = scales
            converted[stem + "biases"] = biases
            quantized += 1
        else:
            converted[key] = value
    mx.save_safetensors(str(out / "model.safetensors"), converted, metadata={"format": "mlx"})
    return (f"the text tower's {quantized - 1} projections and its token table quantized to {bits}-bit "
            f"(affine, group {GROUP_SIZE}); every other tensor kept as published (bfloat16), under its "
            "upstream name; `auto_map` removed from the configs; no Python model code copied")


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(r) + " |" for r in rows])


def card(precision, size_mb, script_sha, parity, pictures, versus, machine):
    quant = "" if precision == "bf16" else "\nbase_model_relation: quantized"
    sections = []
    if versus:
        names = list(next(iter(versus["models"].values()))["ndcg10"].keys())
        rows = [[m["label"]] + [f"{m['ndcg10'][n]:.3f}" for n in names] + [f"{m['average']:.3f}"]
                for m in versus["models"].values() if m["average"] is not None]
        sections.append(f"""## Text retrieval, measured

Upstream says of this model: "The model targets natural images and videos. Documents,
OCR-heavy content and code are out of scope for this release." These are nDCG@10 on four
text retrieval sets, 512 tokens, beside voyage-4-nano, the text embedder Frigate also
ships. Use this model for text retrieval knowing these numbers.

{table(["Model"] + names + ["average"], rows)}
""")
    if parity:
        rows = [[name, f"{v['reference']:.4f}", f"{v['this']:.4f}"] for name, v in parity["ndcg10"].items()]
        sections.append(f"""## Parity: text

Frigate's `FrigateEmbedder` on this snapshot (512 tokens) against the upstream model in
PyTorch, float32. nDCG@10:

{table(["Dataset", "Upstream (PyTorch, fp32)", "This snapshot (Frigate/MLX)"], rows)}

Mean cosine to the upstream vectors: {parity['cos_mean']:.5f} (minimum {parity['cos_min']:.5f}); no
non-finite values.
""")
    if pictures:
        rows = [[name, f"{v['reference'] * 100:.1f}", f"{v['this'] * 100:.1f}"] for name, v in pictures["recall1"].items()]
        sections.append(f"""## Parity: pictures

{pictures['count']:,} photographs and {pictures['captions']:,} captions (Flickr30k, the 1k test split),
`keep_ratio` at 448 px. Both sides embed the same decoded pixels. Recall at 1, %:

{table(["Direction", "Upstream (PyTorch, fp32)", "This snapshot (Frigate/MLX)"], rows)}

Mean cosine of the picture vectors to upstream's: {pictures['cos_mean']:.5f} (minimum {pictures['cos_min']:.5f}).
Frigate's picture tower in float32 matches upstream to 1.00000; the difference here is
bfloat16 arithmetic, the precision the weights are published in.
""")
    if machine:
        rows = [[r["what"], r["value"]] for r in machine["rows"]]
        sections.append(f"""## Memory and speed

{machine['machine']}, through `FrigateEmbedder`:

{table(["", ""], rows)}
""")
    body = "\n".join(sections)
    return f"""---
license: apache-2.0
library_name: mlx
base_model: {UPSTREAM}{quant}
pipeline_tag: feature-extraction
language:
- multilingual
tags:
- mlx
- embeddings
- image-text-retrieval
- contrastive
---

# Mistral Multimodal Embed 1B (MLX, {precision})

An MLX conversion of [{UPSTREAM}](https://huggingface.co/{UPSTREAM})
at revision `{UPSTREAM_REVISION}`, packaged for on-device embedding through
[Frigate](https://github.com/rao-studios/Frigate). Unofficial: not affiliated with or
endorsed by Mistral AI.

One 1,024-dimension space for text and pictures: a caption and its picture land near each
other. No prompts; a text is embedded as it is.

- Weights: `model.safetensors`, {size_mb:,.0f} MB. Text tower {precision}; picture tower, video
  encoder and projections bfloat16, as published. Every upstream tensor is here under its
  upstream name.
- Text tower: 14 layers, hidden 1,792, causal attention with rotary positions, read at
  the end-of-sequence token, projected to 1,024, L2-normalised.
- Picture tower: 24-layer ViT, hidden 1,024, 14 px patches, 2D rotary positions, 2×2
  patch merge, global max, projected to 1,024, L2-normalised. Pictures keep their aspect
  ratio: the longest side goes to 448 px, both sides up to a multiple of 28, resized as
  OpenCV's `INTER_AREA` does.
- Video: the temporal encoder's weights are in the file; Frigate does not run them.
- No Python model code is included. Frigate carries its own implementation
  (`Sources/mlx_embeddings/MistralContrastive*.swift`).

## Use with Frigate

```swift
let embedder = FrigateEmbedder(profile: .mistralMultimodalEmbed)
let captions = try await embedder.embed(["a lighthouse at dusk"])
let pictures = try await embedder.embed(pictures: [PicturePixels(width: w, height: h, rgb: bytes)!])
```

{body}
## Licence

Apache-2.0, as upstream. `LICENSE.txt` is the upstream licence and `NOTICE.txt` states the
source and what Rao Studios changed. Conversion script:
`scripts/embedders/convert_mistral_embed.py` in rao-studios/Frigate, sha256 `{script_sha}`.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["bf16", "4bit", "5bit", "6bit", "8bit"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", help="a local upstream snapshot instead of downloading")
    ap.add_argument("--parity", help="parity.py --json: text nDCG@10 and cosines")
    ap.add_argument("--pictures", help="parity_pictures.py --json: recall at 1 and cosines")
    ap.add_argument("--versus", help="leaderboard.py --json: nDCG@10 beside voyage-4-nano")
    ap.add_argument("--machine", help='JSON {"machine": ..., "rows": [{"what", "value"}]}')
    ap.add_argument("--card-only", action="store_true", help="rewrite README.md, leave the weights")
    args = ap.parse_args()

    src = fetch_source(args.source)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    script_sha = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    bits = None if args.precision == "bf16" else int(args.precision[:-3])

    if not args.card_only:
        for name in COPIED:
            shutil.copyfile(resolve(src, name), out / name)
        shutil.copyfile(resolve(src, "LICENSE"), out / "LICENSE.txt")
        changes = convert_weights(src, out, bits)
        for name in CONFIGS:
            config = strip_auto_map(json.loads(resolve(src, name).read_text()))
            if name == "config.json" and bits is not None:
                config["quantization"] = {"group_size": GROUP_SIZE, "bits": bits}
            (out / name).write_text(json.dumps(config, indent=2) + "\n")
        (out / "NOTICE.txt").write_text(NOTICE.format(
            upstream=UPSTREAM, revision=UPSTREAM_REVISION, changes=changes, script_sha=script_sha))

    def read(path):
        return json.loads(pathlib.Path(path).read_text()) if path else None
    size_mb = (out / "model.safetensors").stat().st_size / 1e6
    (out / "README.md").write_text(card(
        args.precision, size_mb, script_sha,
        read(args.parity), read(args.pictures), read(args.versus), read(args.machine)))
    print(f"wrote {out} ({size_mb:.0f} MB weights, {args.precision})")


if __name__ == "__main__":
    sys.exit(main())
