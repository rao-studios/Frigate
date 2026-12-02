#!/usr/bin/env python3
"""
WHAT: The fixture Frigate's Swift port of `mistral_contrastive` is held to: a tiny model
      with seeded random weights, run through upstream's own modelling and image
      transform code at the pinned revision.
OUT:  Tests/FrigateTests/Fixtures/mistral-contrastive/
        config.json, model.safetensors   the tiny checkpoint, upstream's key names
        golden.json                      token rows and their vectors, picture sizes and
                                         their vectors, resize cases, the size table
        resize-<n>.f32                   upstream's transform of each resize case (H, W, 3)
PIN:  Weights are drawn wide (σ 0.25) so attention is peaked and a wrong rotary angle,
      mask or merge order moves the output. Test inputs are formulas both sides
      compute, so nothing but the expected values is stored.

  .venv/bin/python make_mistral_goldens.py
"""
import json, math, pathlib
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers.dynamic_module_utils import get_class_from_dynamic_module

UPSTREAM = "mistralai/Mistral-Multimodal-Embed-1B"
REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
OUT = pathlib.Path(__file__).resolve().parents[2] / "Tests/FrigateTests/Fixtures/mistral-contrastive"


def upstream(name):
    return get_class_from_dynamic_module(name, UPSTREAM, revision=REVISION)


def picture_values(height, width):
    """sin(0.37 · index) · 1.5 over (row, column, channel): what the Swift test builds."""
    flat = np.array([math.sin(0.37 * i) * 1.5 for i in range(height * width * 3)], dtype=np.float32)
    return torch.from_numpy(flat.reshape(height, width, 3)).permute(2, 0, 1).contiguous()


def rgb_bytes(width, height):
    """(7x + 13y + 29c + (x·y mod 31)) mod 256: what the Swift test builds."""
    y, x, c = np.meshgrid(np.arange(height), np.arange(width), np.arange(3), indexing="ij")
    return ((7 * x + 13 * y + 29 * c + (x * y) % 31) % 256).astype(np.uint8)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Config = upstream("configuration_mistral_contrastive.MistralContrastiveConfig")
    Model = upstream("modeling_mistral_contrastive.MistralContrastiveModel")
    build_transform = upstream("image_transforms.build_transform")

    config = Config(
        text_vocab_size=48, text_dim=32, text_num_hidden_layers=2, text_num_attention_heads=2,
        text_head_dim=16, text_intermediate_size=64, eos_token_id=2,
        vision_dim=32, vision_num_hidden_layers=2, vision_num_attention_heads=2, vision_head_dim=16,
        vision_intermediate_size=64, temporal_num_hidden_layers=1, temporal_num_attention_heads=2,
        projection_dim=16)
    torch.manual_seed(7)
    model = Model(config).eval()
    with torch.no_grad():
        for name, value in model.named_parameters():
            if value.ndim >= 2:
                value.normal_(0, 0.25)
            elif name != "logit_scale":
                value.uniform_(0.5, 1.5)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(OUT / "model.safetensors"))
    kept = {k: v for k, v in config.to_dict().items()
            if k.startswith(("text_", "vision_", "temporal_")) or k in (
                "eos_token_id", "projection_dim", "patch_size", "spatial_merge_size", "num_channels",
                "ln_pre", "logit_scale_init", "model_type")}
    (OUT / "config.json").write_text(json.dumps(kept, indent=2) + "\n")

    golden = {"upstream": UPSTREAM, "revision": REVISION}
    with torch.inference_mode():
        # Text: a padded batch under a mask, and one row with no mask whose first EOS
        # is not its last token.
        rows = [[1, 5, 9, 14, 30, 41, 2], [1, 7, 2]]
        pad, width = 11, 8
        ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows])
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])
        golden["text"] = {"rows": rows, "pad": pad, "width": width,
                          "vectors": model.get_text_features(ids, mask).tolist()}
        inner = [1, 20, 2, 33, 17, 2]
        golden["first_eos"] = {"row": inner, "vector": model.get_text_features(torch.tensor([inner]))[0].tolist()}

        # Pictures: two sizes, one of them a single merged token.
        golden["pictures"] = []
        for height, width_ in ((56, 84), (28, 28), (84, 56)):
            vector = model.get_image_features([picture_values(height, width_)])[0].tolist()
            golden["pictures"].append({"height": height, "width": width_, "vector": vector})

    # The image transform at a small size, on every path OpenCV's area resize has.
    golden["resize"] = []
    cases = [(60, 40, "both sides shrink"), (56, 28, "one side halves, one stays"),
             (84, 84, "a whole-number shrink"), (15, 10, "both sides grow"),
             (30, 10, "one side shrinks, one grows")]
    transform = build_transform("keep_ratio", 28, use_cv2_resize=True)
    for index, (width_, height, what) in enumerate(cases):
        out = transform(Image.fromarray(rgb_bytes(width_, height), "RGB")).permute(1, 2, 0).contiguous().numpy()
        out.astype(np.float32).tofile(OUT / f"resize-{index}.f32")
        golden["resize"].append({"width": width_, "height": height, "what": what, "longest": 28,
                                 "to_width": out.shape[1], "to_height": out.shape[0], "file": f"resize-{index}.f32"})

    # keep_ratio's size rule at 448, ties included (Python rounds half to even).
    sizes = [(500, 333), (4032, 3024), (896, 57), (896, 59), (1, 1000), (449, 30), (27, 28), (448, 448),
             (460, 100), (200, 900), (640, 480), (3, 3)]
    golden["sizes"] = []
    for width_, height in sizes:
        scale = 448 / max(height, width_)
        new_h, new_w = max(round(height * scale), 1), max(round(width_ * scale), 1)
        golden["sizes"].append({"width": width_, "height": height,
                                "to_width": ((new_w - 1) // 28 + 1) * 28, "to_height": ((new_h - 1) // 28 + 1) * 28})

    (OUT / "golden.json").write_text(json.dumps(golden) + "\n")
    print("wrote", OUT, sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
