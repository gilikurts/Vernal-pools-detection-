"""
RemoteCLIP (Liu et al. 2023) scores every image: how likely it shows "not a pool".
No training: the model compares the image with each description below.

Usage:  python clip_score.py
Input:  dataset.csv, images/clip/, model/RemoteCLIP-ViT-B-32.pt
Output: dataset.csv + columns  clip_top (best description), p_not_pool (0-1), clip_says (pool | not_pool)
        review.html            100 candidates CLIP calls pool + 100 it calls not a pool, shuffled;
                               mark each (CLIP's answer not shown), press "Save" -> labels.csv
"""
import json
from pathlib import Path

import open_clip
import pandas as pd
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model" / "RemoteCLIP-ViT-B-32.pt"

NOT_POOL = ["a building roof", "a paved road", "a parking lot", "greenhouses", "shade nets", "solar panels",
            "a construction site", "a quarry", "a concrete-lined reservoir", "a sports field", "a paved plaza",
            "a playground", "a swimming pool"]
POOL = ["a pond with water", "a vegetated depression", "a wetland", "bare soil", "grassland or shrubland",
        "an agricultural field", "trees"]
LABELS = NOT_POOL + POOL


def scores(paths):
    """Probability of each description, per image."""
    if not MODEL.exists():  # first run: download RemoteCLIP (~577 MB)
        from huggingface_hub import hf_hub_download
        hf_hub_download("chendelong/RemoteCLIP", MODEL.name, local_dir=MODEL.parent)
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32")
    model.load_state_dict(torch.load(MODEL, map_location="cpu"))
    model.eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad():
        text = model.encode_text(tok([f"a satellite image of {d}" for d in LABELS]))
        text /= text.norm(dim=-1, keepdim=True)
        out = []
        for i in range(0, len(paths), 32):
            imgs = torch.stack([preprocess(Image.open(HERE / p).convert("RGB")) for p in paths[i:i + 32]])
            f = model.encode_image(imgs)
            f /= f.norm(dim=-1, keepdim=True)
            out.append((100 * f @ text.T).softmax(dim=-1))
    return torch.cat(out).numpy()


def main():
    d = pd.read_csv(HERE / "dataset.csv")
    p = scores(list(d.clip_image))
    d["clip_top"] = [LABELS[i] for i in p.argmax(axis=1)]
    d["p_not_pool"] = p[:, :len(NOT_POOL)].sum(axis=1).round(3)
    d["clip_says"] = (d.p_not_pool >= 0.5).map({True: "not_pool", False: "pool"})
    d.to_csv(HERE / "dataset.csv", index=False, encoding="utf-8-sig")

    cand = d[d.group == "candidate"]
    print(cand.clip_says.value_counts().to_string())

    # review sample: up to 100 of each CLIP answer, shuffled; the page doesn't show CLIP's answer
    sample = pd.concat([g.sample(min(len(g), 100), random_state=0) for _, g in cand.groupby("clip_says")])
    items = sample.sample(frac=1, random_state=0)[["id", "review_image"]]
    page = (HERE / "review_template.html").read_text().replace("__ITEMS__", json.dumps(items.to_dict("records")))
    (HERE / "review.html").write_text(page)
    print("Open review.html")


if __name__ == "__main__":
    main()
