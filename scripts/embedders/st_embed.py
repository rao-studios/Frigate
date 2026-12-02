# Embed the benchmark sets with a sentence-transformers model, each with its own
# documented prompts and pooling, truncated to 512 tokens (Frigate's cap) and
# cut to 1024 dims where the model is larger. Writes data/<set>.<tag>.f32.
#   .venv/bin/python st_embed.py <tag> <set> [<set> ...]
# A `contrastive` row is a two-tower model with no prompts (Mistral Multimodal Embed):
# its text tower is called directly, framed as Frigate frames it.
import json, sys, time, pathlib
import numpy as np
import torch

D = pathlib.Path(__file__).parent / 'data'
E5 = 'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: '

MODELS = {
    'voyage4nano': dict(id='voyageai/voyage-4-nano', remote=True, dim=1024, dtype='bfloat16'),
    'pplx06bf':    dict(id='perplexity-ai/pplx-embed-v1-0.6b', remote=True, dim=1024, dtype='bfloat16'),
    'pplx06':      dict(id='perplexity-ai/pplx-embed-v1-0.6b', remote=True, dim=1024, fp32=True),
    'arcticl2':    dict(id='Snowflake/snowflake-arctic-embed-l-v2.0', remote=False, dim=1024),
    'bgem3':       dict(id='BAAI/bge-m3', remote=False, dim=1024),
    'me5inst':     dict(id='intfloat/multilingual-e5-large-instruct', remote=False, dim=1024, query_prompt=E5),
    'qwen06st':    dict(id='Qwen/Qwen3-Embedding-0.6B', remote=False, dim=1024,
                        query_prompt='Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:'),
    'mxbai':       dict(id='mixedbread-ai/mxbai-embed-large-v1', remote=False, dim=1024),
    'mistralmm':   dict(id='mistralai/Mistral-Multimodal-Embed-1B', contrastive=True, dim=1024, fp32=True,
                        revision='bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff'),
}
MAX_TOKENS = 512

tag, sets = sys.argv[1], sys.argv[2:]
spec = MODELS[tag]
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
dtype = torch.float32 if spec.get('fp32') else getattr(torch, spec.get('dtype', 'float16'))


def contrastive_encoder(spec):
    """Text tower of a two-tower model: <s> body </s>, the body cut so the frame fits
    MAX_TOKENS (FrigateEmbedder.TokenFrame.fit), right-padded, read at the EOS."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec['id'], revision=spec['revision'])
    net = AutoModel.from_pretrained(spec['id'], revision=spec['revision'], trust_remote_code=True,
                                    torch_dtype=dtype).eval().to(device)
    bos, eos, pad = tok.bos_token_id, tok.eos_token_id, tok.pad_token_id

    def encode(texts, batch_size=16):
        rows = [[bos] + tok(t, add_special_tokens=False)['input_ids'][:MAX_TOKENS - 2] + [eos] for t in texts]
        order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))
        out = np.zeros((len(rows), spec['dim']), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            pick = order[start:start + batch_size]
            width = max(len(rows[i]) for i in pick)
            ids = torch.tensor([rows[i] + [pad] * (width - len(rows[i])) for i in pick], device=device)
            mask = torch.tensor([[1] * len(rows[i]) + [0] * (width - len(rows[i])) for i in pick], device=device)
            with torch.inference_mode():
                out[pick] = net.get_text_features(ids, mask).float().cpu().numpy()
        return out
    return encode


if spec.get('contrastive'):
    encode_contrastive = contrastive_encoder(spec)
    print(f'{tag}: {spec["id"]} on {device}, no prompts', flush=True)
else:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(spec['id'], trust_remote_code=spec['remote'], device=device,
                                truncate_dim=spec['dim'], model_kwargs={'torch_dtype': dtype})
    model.max_seq_length = MAX_TOKENS
    print(f'{tag}: {spec["id"]} on {device}, prompts={getattr(model, "prompts", {})}', flush=True)

for name in sets:
    out = D / f'{name}.{tag}.f32'
    if out.exists():
        continue
    texts = [json.loads(l)['text'] for l in open(D / f'{name}.jsonl')]
    is_query = '_queries' in name
    t0 = time.time()
    kwargs = dict(batch_size=16, convert_to_numpy=True, show_progress_bar=False)
    if spec.get('contrastive'):
        vecs = encode_contrastive(texts)
    elif is_query and 'query_prompt' in spec:
        vecs = model.encode(texts, prompt=spec['query_prompt'], **kwargs)
    elif is_query:
        vecs = model.encode_query(texts, **kwargs)
    else:
        vecs = model.encode_document(texts, **kwargs)
    vecs = np.asarray(vecs, dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True).clip(1e-9)
    assert vecs.shape == (len(texts), spec['dim']), vecs.shape
    vecs.tofile(out)
    print(f'  {name}: {vecs.shape} in {time.time() - t0:.0f}s ({len(texts) / (time.time() - t0):.1f}/s)', flush=True)
