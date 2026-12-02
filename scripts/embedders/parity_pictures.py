#!/usr/bin/env python3
"""
WHAT: Does a Frigate build of a two-tower model put pictures and their captions where
      the reference does? Cosine per picture and per caption between two vector tags in
      data/, and recall at 1 in both directions (a caption finds its picture; a picture
      finds one of its captions) under each tag.
IN:   data/<set>_pictures.<tag>.f32 and data/<set>_captions.<tag>.f32 for both tags
      (st_embed_pictures.py and st_embed.py write the reference; `embedprobe … picture`
      and `embedprobe … document` the candidate), data/<set>_pictures.jsonl ({"id"}),
      data/<set>_captions.jsonl ({"id", "text", "picture"}).
OUT:  A table on stdout; with --json, the pictures block convert_mistral_embed.py puts on
      the card.
PIN:  Targets, the quantized row of README § Targets: mean cos ≥ 0.995 and min ≥ 0.98, for
      the pictures and for the captions; recall at 1 no more than 1 point under the
      reference in either direction; no non-finite rows.

  python3 parity_pictures.py mistralmm fmistral8 --json build/mistral-pictures-8bit.json
"""
import argparse, json
import numpy as np
import evaluate as ev


def recall1(captions, pictures, owner):
    """(caption → its picture, picture → one of its captions), as fractions."""
    scores = captions @ pictures.T
    to_picture = float(np.mean(np.argmax(scores, axis=1) == owner))
    to_text = float(np.mean(owner[np.argmax(scores, axis=0)] == np.arange(pictures.shape[0])))
    return to_picture, to_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--set", default="flickr1k")
    ap.add_argument("--json")
    args = ap.parse_args()

    picture_ids = ev.ids(f"{args.set}_pictures")
    row = {pid: i for i, pid in enumerate(picture_ids)}
    owner = np.array([row[json.loads(l)["picture"]] for l in open(ev.D / f"{args.set}_captions.jsonl")])

    vectors, nonfinite = {}, 0
    for tag in (args.reference, args.candidate):
        pictures = ev.load(f"{args.set}_pictures", tag)
        captions = ev.load(f"{args.set}_captions", tag)
        if tag == args.candidate:
            nonfinite = int((~np.isfinite(pictures)).any(1).sum() + (~np.isfinite(captions)).any(1).sum())
        vectors[tag] = (ev.unit(pictures), ev.unit(captions))

    picture_cos = np.sum(vectors[args.reference][0] * vectors[args.candidate][0], axis=1)
    caption_cos = np.sum(vectors[args.reference][1] * vectors[args.candidate][1], axis=1)
    reference = recall1(vectors[args.reference][1], vectors[args.reference][0], owner)
    candidate = recall1(vectors[args.candidate][1], vectors[args.candidate][0], owner)
    recall = {
        "Caption finds its picture": {"reference": reference[0], "this": candidate[0]},
        "Picture finds one of its captions": {"reference": reference[1], "this": candidate[1]},
    }

    checks = {
        "pictures: mean cos ≥ 0.995": picture_cos.mean() >= 0.995,
        "pictures: min cos ≥ 0.98": picture_cos.min() >= 0.98,
        "captions: mean cos ≥ 0.995": caption_cos.mean() >= 0.995,
        "captions: min cos ≥ 0.98": caption_cos.min() >= 0.98,
        "recall at 1 within 1 point, both directions": all(v["reference"] - v["this"] <= 0.01 for v in recall.values()),
        "no non-finite rows": nonfinite == 0,
    }
    print(f"{len(picture_ids)} pictures, {len(owner)} captions")
    print(f"{'recall at 1':36s}{'reference':>11s}{'candidate':>11s}")
    for name, v in recall.items():
        print(f"{name:36s}{v['reference'] * 100:10.1f}%{v['this'] * 100:10.1f}%")
    for name, cos in (("pictures", picture_cos), ("captions", caption_cos)):
        print(f"{name} cosine: mean {cos.mean():.5f}, min {cos.min():.5f}, p1 {np.percentile(cos, 1):.5f}")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    verdict = all(checks.values())
    print("verdict:", "PASS" if verdict else "FAIL")
    if args.json:
        json.dump({"count": len(picture_ids), "captions": int(len(owner)), "recall1": recall,
                   "cos_mean": float(picture_cos.mean()), "cos_min": float(picture_cos.min()),
                   "caption_cos_mean": float(caption_cos.mean()), "caption_cos_min": float(caption_cos.min()),
                   "pass": bool(verdict)}, open(args.json, "w"), indent=2)
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
