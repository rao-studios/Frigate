#!/usr/bin/env python3
"""
WHAT: What an embedder costs this Mac through FrigateEmbedder: the memory its text tower
      holds, the peak while it embeds (the larger of 64 texts of 512 tokens and a whole
      corpus of mixed lengths, in batches of 8), the documents it embeds a second, and,
      for a model with a picture tower, the same with that tower loaded.
IN:   An embedprobe spec (org/repo, org/repo@sha, or a folder starting ./ / or ~),
      data/long512.jsonl (64 texts each longer than 512 tokens; this script writes it from
      data/scifact_corpus.jsonl), data/scifact_corpus.jsonl, and with --pictures
      data/flickr1k_pictures.rgb.jsonl (st_embed_pictures.py).
OUT:  A table on stdout; with --json, {"machine", "rows": [{"what", "value"}], "numbers"}:
      the block convert_mistral_embed.py --machine puts on the card, and the numbers AII's
      class floor and Craft's onboarding rows are set from.
PIN:  Run it with nothing else on the GPU: another model decoding halves the rate and
      shares the allocator's peak. Memory is MLX's own count (active after the run, peak
      during it) and the process's physical footprint, which is what Activity Monitor shows.

  python3 machine.py ./build/Mistral-Multimodal-Embed-1B-mlx-8bit --pictures --json build/mistral-machine.json
  python3 machine.py ~/.rao/models/huggingface/snapshots/models/rao-studios/voyage-4-nano-mlx-8bit --dim 1024
"""
import argparse, json, pathlib, re, subprocess, tempfile

HERE = pathlib.Path(__file__).parent
D = HERE / "data"
PROBE = HERE / "embedprobe/.build/release/embedprobe"


def long_texts():
    path = D / "long512.jsonl"
    if not path.exists():
        rows = [json.loads(l) for l in open(D / "scifact_corpus.jsonl")]
        with open(path, "w") as f:
            for i in range(64):
                text = " ".join(r["text"] for r in rows[i * 4:(i + 1) * 4])
                f.write(json.dumps({"id": f"long-{i}", "text": text}) + "\n")
    return path


def probe(spec, role, source, extra):
    """One embedprobe run: the numbers on its last stderr line, and its row count."""
    with tempfile.NamedTemporaryFile(suffix=".f32") as out:
        done = subprocess.run([str(PROBE), spec, role, str(source), out.name] + extra,
                              capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"embedprobe failed on {source}:\n{done.stderr[-2000:]}")
    line = [l for l in done.stderr.splitlines() if l.startswith("memory:")][-1]
    numbers = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", line)}
    numbers["rows"] = sum(1 for _ in open(source))
    return numbers


def gb(n):
    return f"{n / 1e9:.2f} GB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--dim", type=int)
    ap.add_argument("--pictures", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()
    extra = ["--dim", str(args.dim)] if args.dim else []

    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    memory = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) >> 30

    full = probe(args.spec, "document", long_texts(), extra)
    corpus = probe(args.spec, "document", D / "scifact_corpus.jsonl", extra)
    # A corpus of mixed lengths peaks above 64 texts of one length: the larger of the two is the peak.
    peak = max(full["peak"], corpus["peak"])
    footprint = max(full["peak_footprint"], corpus["peak_footprint"])
    rows = [
        {"what": "Text tower in memory", "value": gb(full["active"])},
        {"what": "Peak while embedding (batches of 8, up to 512 tokens)", "value": gb(peak)},
        {"what": "Process footprint at its highest", "value": gb(footprint)},
        {"what": "Documents a second (SciFact, 5,183 abstracts)", "value": f"{corpus['rows'] / corpus['seconds']:.0f}"},
    ]
    numbers = {"text": full, "corpus": corpus, "peak": peak, "peak_footprint": footprint}
    if args.pictures:
        pictures = probe(args.spec, "picture", D / "flickr1k_pictures.rgb.jsonl", [])
        numbers["pictures"] = pictures
        rows += [
            {"what": "Text and picture towers in memory", "value": gb(pictures["active"])},
            {"what": "Peak while embedding pictures (batches of 4)", "value": gb(pictures["peak"])},
            {"what": "Pictures a second (Flickr30k test, 1,000)", "value": f"{pictures['rows'] / pictures['seconds']:.1f}"},
        ]

    machine = f"{chip}, {memory} GB"
    print(machine)
    for row in rows:
        print(f"  {row['what']:48s}{row['value']:>10s}")
    if args.json:
        json.dump({"machine": machine, "rows": rows, "numbers": numbers}, open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
