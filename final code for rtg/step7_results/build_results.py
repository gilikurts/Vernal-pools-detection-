"""
Final layer and numbers.

For pools seen in 2+ winters: your label decides where you labeled; elsewhere the trained model (step 6).

Usage:  python build_results.py
Input:  step5_tags/output/pools_tagged.gpkg, step6_review/dataset.csv, and every step's output for the counts
Output: output/winter_pools.gpkg   layer "candidates" (all clean pools, every column)
                                    layer "final_pools" (2+ winters, final_call = maybe, not touching an RTG pool)
        output/winter_pools.csv     the same as a table, with lat/lon
        output/summary.csv          pools left and RTG pools found after each step
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "output"
CRS = "EPSG:2039"


def rtg_found(pools):
    """RTG pools inside the Planet coverage touched by a pool (4 m buffer)."""
    rtg = gpd.read_file(ROOT / "data" / "rtg_layer_sept2026.gpkg").to_crs(CRS)
    cov = gpd.read_file(ROOT / "step1_depressions" / "output" / "planet_coverage.gpkg").to_crs(CRS).union_all()
    rtg = rtg[rtg.geometry.representative_point().within(cov)]
    hit = gpd.sjoin(gpd.GeoDataFrame(geometry=rtg.geometry.buffer(4)),
                    gpd.GeoDataFrame(geometry=pools.geometry.buffer(4)), predicate="intersects")
    return hit.index.nunique()


def main():
    OUT.mkdir(exist_ok=True)
    pools = gpd.read_file(ROOT / "step5_tags" / "output" / "pools_tagged.gpkg").to_crs(CRS)
    review = pd.read_csv(ROOT / "step6_review" / "dataset.csv")
    review = review[["pool_id", "clip_top", "probe_p_no", "probe_says", "label"]].rename(
        columns={"clip_top": "clip_sees", "probe_p_no": "model_p_not_pool", "probe_says": "model_says", "label": "your_label"})
    pools = pools.merge(review, on="pool_id", how="left")
    pools["final_call"] = pools.your_label.fillna(pools.model_says)
    pools["final_source"] = pools.your_label.notna().map({True: "you", False: "model"}).where(pools.final_call.notna())
    wgs = pools.geometry.centroid.to_crs(4326)
    pools["lat"], pools["lon"] = wgs.y.round(6), wgs.x.round(6)
    pools = pools.drop(columns=[c for c in pools if c.startswith("vote_") or c == "verdict"])

    option = pools[(pools.n_years >= 2) & (pools.final_call == "maybe")]
    rtg = gpd.read_file(ROOT / "data" / "rtg_layer_sept2026.gpkg").to_crs(CRS)
    in_rtg = gpd.sjoin(gpd.GeoDataFrame(geometry=option.geometry.buffer(4)),
                       gpd.GeoDataFrame(geometry=rtg.geometry.buffer(4)), predicate="intersects").index.unique()
    final = option.drop(index=in_rtg)
    out = OUT / "winter_pools.gpkg"
    pools.to_file(out, layer="candidates", driver="GPKG")
    final.to_file(out, layer="final_pools", driver="GPKG")
    pools.drop(columns="geometry").to_csv(OUT / "winter_pools.csv", index=False, encoding="utf-8-sig")

    merged = gpd.read_file(ROOT / "step3_merge_years" / "output" / "pools_merged.gpkg")
    steps = [("3 merged across winters", merged),
             ("4 after filters", pools),
             ("2+ winters", pools[pools.n_years >= 2]),
             ("6 pool option", option),
             ("final: new, not in RTG", final)]
    summary = pd.DataFrame([{"step": s, "pools": len(g), "rtg_found_of_109": rtg_found(g)} for s, g in steps])
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"final: {len(final)} pools ({(final.final_source == 'you').sum()} labeled by you, "
          f"{(final.final_source == 'model').sum()} by the model)")


if __name__ == "__main__":
    main()
