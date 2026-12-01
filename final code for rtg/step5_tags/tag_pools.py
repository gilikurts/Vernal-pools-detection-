"""
Tag every pool with where it is. Nothing is removed.

Columns added:
  zone              urban | green, from the district plans (תמ"מ); TAMA 35 where no plan covers;
                    WorldCover east of the Green Line
  zone_detail       urban, rural_settlement, industry, infrastructure, quarry, water_infra,
                    natural, park, agriculture
  designation, plan the plan's own words and its name
  protected_area    inside a nature reserve, national park (TAMA 35) or forest (TAMA 22)
  zoned_for_development_open_today   zoned urban, but < 30% built-up within 200 m today

Usage:  python tag_pools.py
Input:  step4_filters/output/pools_clean.gpkg, data/zones/, data/worldcover_clipped.tif
Output: output/pools_tagged.gpkg
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask

from zones import TEXTURE_TO_DETAIL, classify, zone_of

ROOT = Path(__file__).resolve().parents[1]
ZONES = ROOT / "data" / "zones"
WORLDCOVER = ROOT / "data" / "worldcover_clipped.tif"
POOLS = ROOT / "step4_filters" / "output" / "pools_clean.gpkg"
OUT = Path(__file__).resolve().parent / "output"
CRS = "EPSG:2039"
DISTRICTS = ["tel_aviv", "merkaz", "haifa", "jerusalem", "darom", "tzafon"]
RING_M, BUILT_FRAC = 200, 0.3


def designation_text(district, row):
    """The designation's words; Haifa and Merkaz store them in other columns."""
    if district == "haifa":
        return row.get("YK")
    text = row.get("TYPE_NAME")
    if (not isinstance(text, str) or not text.strip()) and isinstance(row.get("YEUD_COMP"), str):
        text = row["YEUD_COMP"].split(",", 1)[-1]
    return text


def load_plans():
    """District plans (classified), TAMA 35 textures, and protected areas."""
    parts = []
    for d in DISTRICTS:
        g = gpd.read_file(ZONES / f"tmm_{d}.gpkg").to_crs(CRS)
        parts.append(gpd.GeoDataFrame({
            "designation": [designation_text(d, r) for _, r in g.iterrows()],
            "plan": (g["PLAN_NAME"] if "PLAN_NAME" in g else g.get("plan_name", pd.Series(index=g.index, dtype=object))).values,
        }, geometry=g.geometry.values, crs=CRS))
    plans = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=CRS)
    plans["zone_detail"] = plans["designation"].map(classify)
    plans["zone"] = plans["zone_detail"].map(zone_of)
    plans = plans[plans["zone"].notna()].copy()
    plans["geometry"] = plans.geometry.make_valid()
    plans = plans.explode(index_parts=False)
    plans = plans[plans.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)

    tex = gpd.read_file(ZONES / "tama35_textures.gpkg").to_crs(CRS)
    tex = gpd.GeoDataFrame({"designation": tex["TYPENAME"], "zone_detail": tex["TYPENAME"].map(TEXTURE_TO_DETAIL)},
                           geometry=tex.geometry.make_valid(), crs=CRS)
    tex = tex[tex["zone_detail"].notna()]

    protected = pd.concat([gpd.read_file(ZONES / f).to_crs(CRS).geometry
                           for f in ("tama35_reserves.gpkg", "tama35_forests.gpkg")], ignore_index=True)
    return plans, tex, gpd.GeoDataFrame(geometry=protected.make_valid(), crs=CRS)


def majority(pools, layer, cols):
    """For each pool, the layer row covering most of its area."""
    inter = gpd.overlay(pools[["_pid", "geometry"]], layer[cols + ["geometry"]], how="intersection", keep_geom_type=True)
    inter["_a"] = inter.geometry.area
    return inter[inter["_a"] > 0].sort_values("_a", ascending=False).drop_duplicates("_pid").set_index("_pid")


def ring_landcover(pools):
    """Share of built-up (50) and cropland (40) WorldCover pixels within 200 m around each pool."""
    ring = pools.geometry.buffer(RING_M).difference(pools.geometry)
    built, crop = [], []
    with rasterio.open(WORLDCOVER) as src:
        for g in gpd.GeoSeries(ring, crs=CRS).to_crs(src.crs):
            try:
                img, _ = mask(src, [g.__geo_interface__], crop=True, filled=True, nodata=0)
                px = img[0][img[0] > 0]
            except ValueError:
                px = np.array([])
            built.append((px == 50).mean() if len(px) else np.nan)
            crop.append((px == 40).mean() if len(px) else np.nan)
    return np.array(built), np.array(crop)


def tag(pools, plans, tex, protected):
    pools = pools.reset_index(drop=True)
    pools["_pid"] = range(len(pools))
    pools["geometry"] = pools.geometry.make_valid()

    best = majority(pools, plans, ["designation", "plan", "zone_detail", "zone"])
    for c in ("designation", "plan", "zone_detail", "zone"):
        pools[c] = pools["_pid"].map(best[c])

    gap = pools["zone"].isna()  # no district plan: TAMA 35 texture
    if gap.any():
        tb = majority(pools[gap], tex, ["designation", "zone_detail"])
        pools.loc[gap, "designation"] = pools.loc[gap, "_pid"].map(tb["designation"])
        pools.loc[gap, "zone_detail"] = pools.loc[gap, "_pid"].map(tb["zone_detail"])
        pools.loc[gap, "zone"] = pools.loc[gap, "zone_detail"].map(zone_of)

    hit = gpd.sjoin(pools[["_pid", "geometry"]], protected, predicate="intersects")["_pid"].unique()
    pools["protected_area"] = pools["_pid"].isin(hit)

    built, crop = ring_landcover(pools)
    open_today = built < BUILT_FRAC
    pools["zoned_for_development_open_today"] = (pools["zone"] == "urban") & open_today

    gap = (pools["zone"].isna() & ~np.isnan(built)).values  # no Israeli plan: land cover today
    pools.loc[gap, "zone"] = np.where(open_today[gap], "green", "urban")
    pools.loc[gap, "zone_detail"] = np.where(~open_today[gap], "urban", np.where(crop[gap] >= 0.5, "agriculture", "natural"))
    return pools.drop(columns="_pid")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=POOLS)
    p.add_argument("--out", default=OUT)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pools = gpd.read_file(args.input).to_crs(CRS)
    tagged = tag(pools, *load_plans())
    tagged.to_file(out / "pools_tagged.gpkg", driver="GPKG")

    print(f"Pools: {len(tagged):,}")
    print(tagged.groupby(["zone", "zone_detail"], dropna=False).size().to_string())
    print(f"Protected area: {tagged.protected_area.sum()}  ·  zoned for development, open today: "
          f"{tagged.zoned_for_development_open_today.sum()}")


if __name__ == "__main__":
    main()
