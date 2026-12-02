#!/usr/bin/env python3
"""
WHAT: How cosine is spread under each embedder: between a query and a passage that
      answers it, a query and a passage that does not, and two unrelated queries. A
      similarity floor tuned under one model means something else under another; this
      is the table a floor is moved across models with.
IN:   Vector tags with files in data/ for the four retrieval sets (st_embed.py or
      embedprobe wrote them).
OUT:  Percentiles per tag; with --at V --base TAG, the value under every other tag that
      sits at the percentile V has among TAG's unrelated query–passage pairs.
PIN:  Unrelated pairs are drawn with a fixed seed, 20 passages a query, never one of
      the query's own.

  .venv/bin/python spread.py voyage4nano mistralmm --at 0.15 --base voyage4nano
"""
import argparse, json
import numpy as np
import evaluate as ev

SETS = ["scifact", "nfcorpus", "germanquad", "alloprof"]
MARKS = [1, 5, 25, 50, 75, 95, 99]


def pairs(tag):
    """Per set, so a model that pulls one language or field together does not have
    that read as relatedness."""
    rng = np.random.default_rng(11)
    out = {}
    for ds in SETS:
        q, d = ev.unit(ev.load(f"{ds}_queries", tag)), ev.unit(ev.load(f"{ds}_corpus", tag))
        qids, dids = ev.ids(f"{ds}_queries"), ev.ids(f"{ds}_corpus")
        row = {doc: i for i, doc in enumerate(dids)}
        qrels = json.load(open(ev.D / f"{ds}_qrels.json"))
        related, unrelated = [], []
        for i, qid in enumerate(qids):
            own = {row[doc] for doc in qrels.get(qid, {}) if doc in row}
            related += [float(q[i] @ d[j]) for j in own]
            others = [j for j in rng.integers(0, len(dids), 20) if j not in own]
            unrelated += (d[others] @ q[i]).tolist()
        a, b = rng.integers(0, len(qids), 4000), rng.integers(0, len(qids), 4000)
        keep = a != b
        out[ds] = {"query, its passage": np.array(related), "query, another passage": np.array(unrelated),
                   "query, another query": np.sum(q[a[keep]] * q[b[keep]], axis=1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--at", type=float, help="a similarity floor tuned under --base")
    ap.add_argument("--base", default="voyage4nano")
    ap.add_argument("--json")
    args = ap.parse_args()

    spread = {tag: pairs(tag) for tag in args.tags}
    result = {}
    print(f"{'':48s}" + "".join(f"{'p' + str(m):>8s}" for m in MARKS) + f"{'mean':>8s}")
    for tag, sets in spread.items():
        result[tag] = {}
        for ds, kinds in sets.items():
            for kind, values in kinds.items():
                cells = "".join(f"{np.percentile(values, m):8.3f}" for m in MARKS)
                print(f"{tag + ' ' + ds + ': ' + kind:48s}{cells}{values.mean():8.3f}")
                result[tag].setdefault(ds, {})[kind] = (
                    {f"p{m}": float(np.percentile(values, m)) for m in MARKS} | {"mean": float(values.mean())})
    if args.at is not None and args.base in spread:
        kind = "query, another passage"
        print(f"\nA floor of {args.at} under {args.base}, moved to each model at the same share of "
              "unrelated query–passage pairs, set by set:")
        result["floor"] = {"base": args.base, "at": args.at, "equivalent": {}}
        for tag, sets in spread.items():
            values, clears = [], []
            for ds in SETS:
                share = float((spread[args.base][ds][kind] < args.at).mean())
                value = float(np.quantile(sets[ds][kind], share))
                values.append(value)
                clears.append(float((sets[ds]["query, its passage"] >= value).mean()))
            mean = float(np.mean(values))
            result["floor"]["equivalent"][tag] = {"mean": mean, "by_set": dict(zip(SETS, values))}
            print(f"  {tag:14s} {mean:.3f}   by set " + " ".join(f"{v:.3f}" for v in values)
                  + f"   related pairs clearing it {np.mean(clears) * 100:.0f}%")
    if args.json:
        json.dump(result, open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
