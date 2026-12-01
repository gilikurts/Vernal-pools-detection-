"""
Learn "pool option" vs "certainly not" from your labels, on top of RemoteCLIP (a small
logistic regression on the image features; CLIP itself is not changed).

Usage:  python train_probe.py
Input:  dataset.csv, labels.csv (from review.html), images/clip/
Output: dataset.csv + column probe_says (maybe | no) and probe_p_no (0-1), for all candidates
        errors.html   the pictures where CLIP / the trained model disagree with you
Accuracy is measured on pictures the model didn't learn from (5-fold cross-validation).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from clip_score import MODEL, HERE

import open_clip


def features(paths):
    """RemoteCLIP image features, one row per picture."""
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32")
    model.load_state_dict(torch.load(MODEL, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        f = torch.cat([model.encode_image(torch.stack([preprocess(Image.open(HERE / p).convert("RGB"))
                                                       for p in paths[i:i + 32]])) for i in range(0, len(paths), 32)])
    return (f / f.norm(dim=-1, keepdim=True)).numpy()


def gallery(title, rows):
    cards = "".join(f'<figure><img src="{r.review_image}"><figcaption>#{r.pool_id} · CLIP: {r.clip_top} '
                    f'({r.p_not_pool:.0%} not pool)</figcaption></figure>' for r in rows.itertuples())
    return f"<h2>{title} ({len(rows)})</h2><div class='grid'>{cards}</div>"


def main():
    d = pd.read_csv(HERE / "dataset.csv")
    d = d.drop(columns=[c for c in ("label", "probe_says", "probe_p_no", "probe_cv") if c in d])
    d = d.merge(pd.read_csv(HERE / "labels.csv"), on="id", how="left")
    X = features(list(d.clip_image))
    lab = d.label.notna().values
    y = (d.label[lab] == "no").values

    clf = LogisticRegression(C=1, max_iter=2000)
    cv = cross_val_predict(clf, X[lab], y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    clip_ok = (d.clip_says[lab] == "not_pool").values == y
    print(f"Labeled: {lab.sum()}  ·  CLIP alone right: {clip_ok.mean():.0%}  ·  trained right: {(cv == y).mean():.0%}")

    clf.fit(X[lab], y)
    d["probe_p_no"] = clf.predict_proba(X)[:, 1].round(3)
    d["probe_says"] = np.where(d.probe_p_no >= 0.5, "no", "maybe")
    d.loc[lab, "probe_cv"] = np.where(cv, "no", "maybe")
    d.to_csv(HERE / "dataset.csv", index=False, encoding="utf-8-sig")
    print(d.probe_says.value_counts().to_string())

    L = d[lab]
    html = ["<meta charset='utf-8'><style>body{font-family:system-ui;margin:16px}"
            ".grid{display:flex;flex-wrap:wrap;gap:8px}figure{margin:0;width:260px}img{width:260px}"
            "figcaption{font-size:12px;color:#555}</style>",
            gallery("CLIP: not a pool · you: pool option", L[(L.clip_says == "not_pool") & (L.label == "maybe")]),
            gallery("CLIP: pool · you: certainly not", L[(L.clip_says == "pool") & (L.label == "no")]),
            gallery("Trained: certainly not · you: pool option", L[(L.probe_cv == "no") & (L.label == "maybe")]),
            gallery("Trained: pool option · you: certainly not", L[(L.probe_cv == "maybe") & (L.label == "no")])]
    (HERE / "errors.html").write_text("".join(html))
    print("Open errors.html")


if __name__ == "__main__":
    main()
