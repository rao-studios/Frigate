# Embedder checks and the two snapshots

`FrigateEmbedder.Profile.known` holds two models, the two on AII's list:

- `rao-studios/voyage-4-nano-mlx-8bit`: an MLX conversion of
  [voyageai/voyage-4-nano](https://huggingface.co/voyageai/voyage-4-nano) (Apache-2.0) at
  revision `67fabc9bef010dabc5f6024aa1b1b6b93410426f`. Text, `voyage-4@1024`.
- `rao-studios/Mistral-Multimodal-Embed-1B-mlx-8bit`: an MLX conversion of
  [mistralai/Mistral-Multimodal-Embed-1B](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)
  (Apache-2.0) at revision `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff`. Text and pictures in one
  space, `mistral-multimodal-embed-1b@1024`. See [Mistral Multimodal Embed](#mistral-multimodal-embed).

This folder builds both snapshots and holds the checks a build must pass before it ships.

## Why voyage-4-nano

These are nDCG@10 averages over SciFact, NFCorpus, GermanQuAD and Alloprof, with every
model at 1024 dimensions and 512 tokens, measured 2026-09-27 against mistral-embed:

| Model | vs mistral-embed |
|---|---|
| voyage-4-nano (bf16) | 96% |
| pplx-embed-v1-0.6B | 96% |
| Qwen3-Embedding-0.6B, reference implementation | 94% |
| Qwen3-Embedding-0.6B, Frigate before the truncation fix | 77% |

voyage-4-nano is also the fastest here: ~47 docs/s bf16 and ~43 docs/s 8-bit on an M4 Max,
346M parameters. It shares an embedding space with Voyage's hosted voyage-4 models.

## Steps (voyage-4-nano)

```bash
cd scripts/embedders
python3 prepare_data.py                       # benchmark sets → data/ (gitignored)
python3 -m venv .venv && .venv/bin/pip install torch "transformers<5" sentence-transformers numpy einops

# 1. Reference vectors: the upstream model under sentence-transformers, bf16.
.venv/bin/python st_embed.py voyage4nano scifact_queries nfcorpus_queries germanquad_queries alloprof_queries \
    scifact_corpus nfcorpus_corpus germanquad_corpus alloprof_corpus

# 2. Build a snapshot (bf16 copies the weights; 8bit quantizes projections + embedding).
python3 convert_voyage.py --precision 8bit --out build/voyage-4-nano-mlx-8bit

# 3. The same texts through FrigateEmbedder (the path Thread takes).
(cd embedprobe && swift build -c release && bash ../../build-metallib.sh release --package .)
P=embedprobe/.build/release/embedprobe
for ds in scifact nfcorpus germanquad alloprof; do
  $P build/voyage-4-nano-mlx-8bit query    data/${ds}_queries.jsonl data/${ds}_queries.f8bit.f32 --dim 1024
  $P build/voyage-4-nano-mlx-8bit document data/${ds}_corpus.jsonl  data/${ds}_corpus.f8bit.f32  --dim 1024
done

# 4. Parity. Exit status 0 means it passes.
python3 parity.py voyage4nano f8bit --quantized --json build/parity-8bit.json

# 5. Rebuild with the parity table on the card, then publish (public repo, rao-studios).
python3 convert_voyage.py --precision 8bit --out build/voyage-4-nano-mlx-8bit --parity build/parity-8bit.json
hf upload rao-studios/voyage-4-nano-mlx-8bit build/voyage-4-nano-mlx-8bit .
```

After publishing, set `FrigateEmbedder.Profile.voyage4NanoRevision` to the repo's commit
sha. That pin is the one place a new conversion ships from.

## Targets

| | bf16 | quantized |
|---|---|---|
| mean cosine to the reference | ≥ 0.999 | ≥ 0.995 |
| minimum cosine | ≥ 0.995 | ≥ 0.98 |
| nDCG@10 drop, averaged over the four sets | ≤ 0.005 | ≤ 0.005 |
| nDCG@10 drop, worst set | ≤ 0.01 | ≤ 0.01 |
| non-finite rows | 0 | 0 |

Ship the smallest precision that passes. On 2026-09-27 the 8-bit build scored mean cosine
0.99956 (minimum 0.99810), with a worst nDCG drop of 0.0009.

## Mistral Multimodal Embed

A two-tower contrastive model: a 14-layer text tower read at its end-of-sequence token, and a
24-layer picture tower (14 px patches, 2D rotary positions, a 2×2 merge, global max). Frigate
carries its own Swift port (`Sources/mlx_embeddings/MistralContrastive*.swift`); no Python model
code ships with the weights. The text tower is quantized, the picture tower kept in bfloat16 as
published. Video's temporal encoder is in the file but not run.

Upstream says: "Documents, OCR-heavy content and code are out of scope for this release." It is
measured against voyage-4-nano anyway, and the numbers go on the card.

```bash
# 1. References: the upstream model in PyTorch, fp32, text and pictures.
.venv/bin/python st_embed.py mistralmm scifact_queries nfcorpus_queries germanquad_queries alloprof_queries \
    scifact_corpus nfcorpus_corpus germanquad_corpus alloprof_corpus
python3 prepare_data.py pictures                         # Flickr30k 1k test split → data/
.venv/bin/python st_embed_pictures.py mistralmm flickr1k # reference picture vectors + decoded pixels
.venv/bin/python st_embed.py mistralmm flickr1k_captions

# 2. A snapshot per precision; ship the smallest that passes.
python3 convert_mistral_embed.py --precision 8bit --out build/Mistral-Multimodal-Embed-1B-mlx-8bit

# 3. Through FrigateEmbedder: text, then pictures and captions.
S=./build/Mistral-Multimodal-Embed-1B-mlx-8bit
for ds in scifact nfcorpus germanquad alloprof; do
  $P $S document data/${ds}_queries.jsonl data/${ds}_queries.fmistral8.f32
  $P $S document data/${ds}_corpus.jsonl  data/${ds}_corpus.fmistral8.f32
done
$P $S picture  data/flickr1k_pictures.rgb.jsonl data/flickr1k_pictures.fmistral8.f32
$P $S document data/flickr1k_captions.jsonl   data/flickr1k_captions.fmistral8.f32

# 4. Parity, text and pictures; memory and speed with nothing else on the GPU; beside voyage.
python3 parity.py mistralmm fmistral8 --quantized --json build/mistral-parity-8bit.json
python3 parity_pictures.py mistralmm fmistral8 --json build/mistral-pictures-8bit.json
python3 machine.py $S --pictures --json build/mistral-machine.json
.venv/bin/python leaderboard.py voyage4nano --json build/versus.json

# 5. The card, then publish (public repo, rao-studios).
python3 convert_mistral_embed.py --precision 8bit --out $S --card-only \
    --parity build/mistral-parity-8bit.json --pictures build/mistral-pictures-8bit.json \
    --versus build/versus.json --machine build/mistral-machine.json
hf upload rao-studios/Mistral-Multimodal-Embed-1B-mlx-8bit $S .
```

Then set `FrigateEmbedder.Profile.mistralMultimodalEmbedRevision` to the repo's commit, and
AII's `AIIModels.embeddingLarge` to the same commit, sizes and measured peak.

Picture targets: the quantized cosine bars for the pictures and for the captions, and recall at 1
within one point of the reference in both directions (a caption finds its picture; a picture finds
one of its captions).

On 2026-12-02 the 8-bit build passed: text mean cosine 0.99972 (minimum 0.99750), worst nDCG
drop 0.0011; pictures mean cosine 0.99928 (minimum 0.98871), recall at 1 82.2% and 95.7% against
82.3% and 95.5%. The 6-bit build missed the text minimum (0.979). On an M4 Max, with the GPU idle,
it holds 0.84 GB for text and peaks at 2.31 GB while embedding, 15 documents a second, against
voyage-4-nano's 0.37 GB, 1.29 GB and 43. Text retrieval averages 0.384 nDCG@10 against
voyage-4-nano's 0.653.

`spread.py` measures how cosine is spread under each model. A similarity floor set under one model
is moved to another at the same percentile of its unrelated query–passage pairs: Thread's graph
floor of 0.15 under voyage-4-nano is 0.48 under this model.

## Other scripts

- `leaderboard.py`: nDCG@10 for every model with vectors in `data/`.
- `machine.py`: an embedder's memory and speed through `FrigateEmbedder`, for a card and AII's class floor.
- `spread.py`: cosine percentiles of related and unrelated pairs per model.
- `speed.py`: docs/s, queries/s and memory for a sentence-transformers model at a given dtype.
- `mistral_embed.py`: mistral-embed baselines. Needs a key in `~/.rao/keys/providers.json`.
- `evaluate.py`: the shared loaders and nDCG, plus the (failed) experiment of mapping another
  model into mistral-embed's space.

## Notes

- **float16:** voyage-4-nano and pplx-embed both overflow float16 on ordinary text and return
  NaN rows. Run bf16 or quantized. `FrigateEmbedder` throws on non-finite output.
- **Licence:** the snapshot carries `LICENSE.txt` verbatim, plus `NOTICE.txt` (the upstream
  notice followed by Rao Studios' modification statement, Apache-2.0 §4(b)).
