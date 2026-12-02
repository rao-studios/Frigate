#!/usr/bin/env python3
"""
WHAT: Fetch the retrieval sets the embedder checks run on into data/: SciFact and
      NFCorpus (English science), GermanQuAD (German) and Alloprof (French), plus
      10k Natural Questions texts for fitting experiments.
      With `pictures`: the Flickr30k 1k test split (1,000 photographs, five captions
      each), for a model with a picture tower.
OUT:  data/<set>_corpus.jsonl, data/<set>_queries.jsonl ({"id", "text"}), data/<set>_qrels.json.
      pictures: data/flickr1k/images/*.jpg, data/flickr1k_pictures.jsonl ({"id", "file"}),
      data/flickr1k_captions.jsonl ({"id", "text", "picture"}).
PIN:  Texts are cut to 1800 characters — about the 512-token budget FrigateEmbedder
      embeds — so every model sees the same words.

  python3 prepare_data.py
  python3 prepare_data.py pictures
"""
import csv, json, pathlib, random, sys, zipfile
from datasets import load_dataset

D = pathlib.Path(__file__).parent / "data"
MAXC = 1800
SETS = {
    "scifact": "mteb/scifact",
    "nfcorpus": "mteb/nfcorpus",
    "germanquad": "mteb/GermanQuAD-Retrieval",
    "alloprof": "mteb/AlloprofRetrieval",
}


def dump(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def first(ds):
    return ds[list(ds.keys())[0]]


def qrels_for(repo):
    attempts = (
        lambda: load_dataset(repo, "default"),
        lambda: load_dataset(repo + "-qrels"),
        lambda: load_dataset(repo, data_files={"test": "qrels/*.parquet"}),
    )
    last = None
    for attempt in attempts:
        try:
            d = attempt()
            return d["test"] if "test" in d else first(d)
        except Exception as e:  # the MTEB repos lay qrels out three ways
            last = e
    raise last


def text_of(row):
    title = (row.get("title") or "").strip()
    body = (row.get("text") or "").strip()
    return ((title + ". " + body) if title else body)[:MAXC]


PICTURES = "nlphuji/flickr_1k_test_image_text_retrieval"


def pictures():
    """Only the .jpg members are written, each under its own base name."""
    from huggingface_hub import hf_hub_download
    images = D / "flickr1k" / "images"
    images.mkdir(parents=True, exist_ok=True)
    archive = zipfile.ZipFile(hf_hub_download(PICTURES, "images_flickr_1k_test.zip", repo_type="dataset"))
    for member in archive.namelist():
        name = pathlib.PurePosixPath(member).name
        if member.startswith("images_flickr_1k_test/") and name.endswith(".jpg") and not name.startswith("."):
            (images / name).write_bytes(archive.read(member))
    rows = list(csv.DictReader(open(hf_hub_download(PICTURES, "test_1k_flickr.csv", repo_type="dataset"))))
    dump(D / "flickr1k_pictures.jsonl", [{"id": r["filename"], "file": str(images / r["filename"])} for r in rows])
    captions = [{"id": f'{r["filename"]}#{k}', "text": text, "picture": r["filename"]}
                for r in rows for k, text in enumerate(json.loads(r["raw"]))]
    dump(D / "flickr1k_captions.jsonl", captions)
    print(f"flickr1k: {len(rows)} pictures, {len(captions)} captions")


def main():
    D.mkdir(exist_ok=True)
    if sys.argv[1:] == ["pictures"]:
        return pictures()
    for name, repo in SETS.items():
        try:
            corpus, queries = first(load_dataset(repo, "corpus")), first(load_dataset(repo, "queries"))
        except Exception:
            corpus = first(load_dataset(repo, data_files={"test": "corpus/*.parquet"}))
            queries = first(load_dataset(repo, data_files={"test": "queries/*.parquet"}))
        rel = {}
        for r in qrels_for(repo):
            if float(r["score"]) > 0:
                rel.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(float(r["score"]))
        qrows = [{"id": str(q["_id"]), "text": q["text"][:MAXC]} for q in queries if str(q["_id"]) in rel]
        crows = [{"id": str(c["_id"]), "text": text_of(c)} for c in corpus]
        dump(D / f"{name}_corpus.jsonl", crows)
        dump(D / f"{name}_queries.jsonl", qrows)
        json.dump(rel, open(D / f"{name}_qrels.json", "w"))
        print(f"{name}: {len(crows)} documents, {len(qrows)} queries")

    random.seed(7)
    nq = load_dataset("sentence-transformers/natural-questions", split="train")
    rows = []
    for i in random.sample(range(len(nq)), 5000):
        rows += [{"text": nq[i]["query"][:MAXC]}, {"text": nq[i]["answer"][:MAXC]}]
    dump(D / "train.jsonl", rows)
    print(f"train: {len(rows)} texts")


if __name__ == "__main__":
    main()
