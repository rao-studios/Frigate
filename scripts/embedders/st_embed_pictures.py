#!/usr/bin/env python3
"""
WHAT: Reference picture vectors from the upstream two-tower model, and the decoded
      pixels FrigateEmbedder is then given, so both sides embed the same bytes.
IN:   data/<set>_pictures.jsonl ({"id", "file"}), from `prepare_data.py pictures`.
OUT:  data/<set>_pictures.<tag>.f32          unit float32 rows, upstream's own image
                                             processor (keep_ratio 448, cv2 INTER_AREA)
      data/<set>/rgb/<id>.rgb                width × height × 3 bytes, PIL's RGB decode
      data/<set>_pictures.rgb.jsonl          {"path", "width", "height"} for
                                             `embedprobe <spec> picture`
PIN:  The pixels are written by the same PIL decode the reference embeds, so a parity
      number is about the resize and the tower, never about two JPEG decoders.

  .venv/bin/python st_embed_pictures.py mistralmm flickr1k
"""
import json, pathlib, sys, time
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

D = pathlib.Path(__file__).parent / "data"
MODELS = {
    "mistralmm": dict(id="mistralai/Mistral-Multimodal-Embed-1B",
                      revision="bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff", dim=1024),
}


def main():
    tag, name = sys.argv[1], sys.argv[2]
    spec = MODELS[tag]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(spec["id"], revision=spec["revision"], trust_remote_code=True)
    model = AutoModel.from_pretrained(spec["id"], revision=spec["revision"], trust_remote_code=True,
                                      dtype=torch.float32).eval().to(device)
    rows = [json.loads(l) for l in open(D / f"{name}_pictures.jsonl")]
    raw = D / name / "rgb"
    raw.mkdir(parents=True, exist_ok=True)

    out = np.zeros((len(rows), spec["dim"]), dtype=np.float32)
    listing, t0 = [], time.time()
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        images = [Image.open(r["file"]).convert("RGB") for r in batch]
        for r, image in zip(batch, images):
            path = raw / (pathlib.Path(r["id"]).stem + ".rgb")
            path.write_bytes(image.tobytes())
            listing.append({"path": str(path), "width": image.width, "height": image.height})
        pixels = [p.to(device) for p in processor(images)["pixel_values"]]
        with torch.inference_mode():
            out[start:start + len(batch)] = model.get_image_features(pixels).float().cpu().numpy()
    out.tofile(D / f"{name}_pictures.{tag}.f32")
    with open(D / f"{name}_pictures.rgb.jsonl", "w") as f:
        for item in listing:
            f.write(json.dumps(item) + "\n")
    print(f"{name}: {out.shape} in {time.time() - t0:.0f}s ({len(rows) / (time.time() - t0):.1f}/s)")


if __name__ == "__main__":
    main()
