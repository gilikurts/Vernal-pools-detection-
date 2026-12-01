"""
One Esri World Imagery picture per pool seen in 2+ winters, for review and for CLIP.

Usage:  python get_images.py
Input:  step5_tags/output/pools_tagged.gpkg
Output: images/review/<id>.png  150 m around the pool, outline in red (for people)
        images/clip/<id>.png    tight crop, no outline (for CLIP)
        dataset.csv             one row per image
Imagery: Esri World Imagery (source: Esri, Maxar, Earthstar Geographics). Undated, mostly summer.
"""
import io
import math
import time
import urllib.request
from pathlib import Path

import geopandas as gpd
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
POOLS = ROOT / "step5_tags" / "output" / "pools_tagged.gpkg"
TILES = HERE / "images" / "tiles"
URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ZOOM = 18           # ~0.5 m per pixel here
VIEW_M = 150        # review picture size
MARGIN_M = 15       # CLIP crop: pool + this margin
MIN_CROP_M = 40


def pixel(lat, lon):
    """Lat/lon -> global pixel at ZOOM."""
    n = 256 * 2 ** ZOOM
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def tile(x, y):
    """One 256 px tile, cached on disk."""
    f = TILES / f"{ZOOM}_{x}_{y}.jpg"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(URL.format(z=ZOOM, x=x, y=y), headers={"User-Agent": "python-urllib"})
        f.write_bytes(urllib.request.urlopen(req, timeout=30).read())
        time.sleep(0.05)
    return Image.open(f).convert("RGB")


def mosaic(px0, py0, px1, py1):
    """Image covering the global pixel box."""
    tx0, ty0, tx1, ty1 = int(px0 // 256), int(py0 // 256), int(px1 // 256), int(py1 // 256)
    img = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            img.paste(tile(tx, ty), ((tx - tx0) * 256, (ty - ty0) * 256))
    return img.crop((int(px0 - tx0 * 256), int(py0 - ty0 * 256), int(px1 - tx0 * 256), int(py1 - ty0 * 256)))


def save_images(item_id, geom_wgs, lat):
    """Review picture (with outline) and CLIP crop (without)."""
    m_per_px = 156543.03 * math.cos(math.radians(lat)) / 2 ** ZOOM
    cx, cy = pixel(geom_wgs.centroid.y, geom_wgs.centroid.x)
    x0, y1 = pixel(geom_wgs.bounds[1], geom_wgs.bounds[0])
    x1, y0 = pixel(geom_wgs.bounds[3], geom_wgs.bounds[2])
    half = max(VIEW_M / 2 / m_per_px, (x1 - x0) / 2 + 10, (y1 - y0) / 2 + 10)
    box = (cx - half, cy - half, cx + half, cy + half)
    img = mosaic(*box)

    crop_half = max(MIN_CROP_M / 2 / m_per_px, max(x1 - x0, y1 - y0) / 2 + MARGIN_M / m_per_px)
    c = (half - crop_half, half - crop_half, half + crop_half, half + crop_half)
    img.crop(tuple(int(v) for v in c)).save(HERE / "images" / "clip" / f"{item_id}.png")

    draw = ImageDraw.Draw(img)
    for poly in getattr(geom_wgs, "geoms", [geom_wgs]):
        pts = [pixel(y, x) for x, y in poly.exterior.coords]
        draw.line([(px - box[0], py - box[1]) for px, py in pts], fill=(255, 0, 0), width=2)
    img.save(HERE / "images" / "review" / f"{item_id}.png")


def main():
    for d in ("review", "clip"):
        (HERE / "images" / d).mkdir(parents=True, exist_ok=True)

    pools = gpd.read_file(POOLS)
    pools = pools[pools.n_years >= 2]
    items = pd.DataFrame({"id": "pool_" + pools.pool_id.astype(str), "group": "candidate", "pool_id": pools.pool_id,
                          "n_years": pools.n_years, "zone_detail": pools.zone_detail, "geometry": pools.geometry})
    items = gpd.GeoDataFrame(items, crs=pools.crs).to_crs(4326)
    items["lat"], items["lon"] = items.geometry.centroid.y.round(6), items.geometry.centroid.x.round(6)

    for n, r in enumerate(items.itertuples(), 1):
        if not (HERE / "images" / "review" / f"{r.id}.png").exists():
            save_images(r.id, r.geometry, r.lat)
        if n % 50 == 0:
            print(f"{n}/{len(items)}", flush=True)

    items["review_image"] = "images/review/" + items.id + ".png"
    items["clip_image"] = "images/clip/" + items.id + ".png"
    items.drop(columns="geometry").to_csv(HERE / "dataset.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(items)} images and dataset.csv")


if __name__ == "__main__":
    main()
