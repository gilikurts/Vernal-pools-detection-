"""
Step 3: merge the same pool across years.

Input:  step2_planet/output/<year>/pools_<year>.gpkg   one file per winter (wet cores from step 2)
Output: step3_merge_years/output/pools_merged.gpkg    one row per pool

Rule: two wet cores (from any year, or the same year) are the same pool if they
touch after each is buffered by BUFFER_M. Grouping is transitive: if A touches B
and B touches C, all three are one pool.

Columns of the output:
  pool_id              running number
  n_years              in how many different winters the pool was seen (1-5)
  years                which winters, e.g. "2021-2022,2023-2024"
  same_year_duplicate  True if two cores of the same winter merged into this pool
  core_area_m2         median core area over the pool's members
  geometry             union of the members (EPSG:2039)

Optional:
  --stats   also write two summary tables:
              recurrence_table.csv   how many pools were seen in 1, 2, ... 5 winters
              pairwise_overlap.csv   per pair of winters: % of row-winter cores that also
                                     appear (same buffer rule) in the column winter
  --rtg     compare with the RTG layer (data/rtg_layer_sept2026.gpkg): only RTG pools
            inside the Planet coverage count; an RTG pool is found if a merged pool
            touches it after both are buffered by RTG_BUFFER_M. Writes rtg_check.csv.
  --input   another folder laid out like step2_planet/output (default: step 2's output)

Usage:
  python merge_years.py
  python merge_years.py --stats --rtg
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree

ROOT = Path(__file__).resolve().parents[1]
STEP2_OUTPUT = ROOT / "step2_planet" / "output"
COVERAGE = ROOT / "step1_depressions" / "output" / "planet_coverage.gpkg"
RTG_LAYER = ROOT / "data" / "rtg_layer_sept2026.gpkg"
OUT_DIR = Path(__file__).resolve().parent / "output"

BUFFER_M = 6.0       # same-pool rule across years
RTG_BUFFER_M = 4.0   # found-in-RTG rule
CRS = "EPSG:2039"


def read_cores(input_dir):
    files = sorted(Path(input_dir).glob("*/pools_*.gpkg"))
    if not files:
        raise SystemExit(f"No pools_<year>.gpkg files under {input_dir}")
    cores = pd.concat([gpd.read_file(f) for f in files], ignore_index=True)
    return gpd.GeoDataFrame(cores, geometry="geometry", crs=CRS)


def touching_pairs(geoms_a, geoms_b):
    """Index pairs (i, j) where geoms_a[i] intersects geoms_b[j]."""
    return STRtree(geoms_b).query(geoms_a, predicate="intersects")


def group_ids(cores):
    """Union-find over cores that touch after buffering; returns a group id per core."""
    buffered = cores.geometry.buffer(BUFFER_M).values
    parent = np.arange(len(cores))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in zip(*touching_pairs(buffered, buffered)):
        if i < j:
            parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(cores))])


def merge(cores):
    cores = cores.assign(_group=group_ids(cores))
    rows = []
    for pool_id, (_, grp) in enumerate(cores.groupby("_group")):
        years = sorted(set(grp["period"]))
        rows.append({
            "pool_id": pool_id,
            "n_years": len(years),
            "years": ",".join(years),
            "same_year_duplicate": len(grp) > len(years),
            "core_area_m2": float(grp["core_area_m2"].median()),
            "geometry": grp.geometry.union_all(),
        })
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=CRS)


def recurrence_table(pools):
    counts = pools["n_years"].value_counts().sort_index()
    table = pd.DataFrame({"years_seen": counts.index, "n_pools": counts.values})
    table["pct_of_total"] = (100 * table["n_pools"] / len(pools)).round(1)
    total = pd.DataFrame([{"years_seen": "TOTAL", "n_pools": len(pools), "pct_of_total": 100.0}])
    return pd.concat([table, total], ignore_index=True)


def pairwise_overlap(cores):
    years = sorted(set(cores["period"]))
    buffered = {y: cores.loc[cores["period"] == y].geometry.buffer(BUFFER_M).values for y in years}
    rows = []
    for a in years:
        row = {"year": a, "n_cores": len(buffered[a])}
        for b in years:
            if a == b:
                row[b] = 100.0
                continue
            hits = np.unique(touching_pairs(buffered[a], buffered[b])[0])
            row[b] = round(100 * len(hits) / max(len(buffered[a]), 1), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def rtg_check(pools):
    rtg = gpd.read_file(RTG_LAYER).to_crs(CRS)
    coverage = gpd.read_file(COVERAGE).to_crs(CRS).union_all()
    rtg["inside_coverage"] = rtg.geometry.representative_point().within(coverage)

    rtg_buf = rtg.geometry.buffer(RTG_BUFFER_M).values
    pool_buf = pools.geometry.buffer(RTG_BUFFER_M).values
    rtg_i, pool_j = touching_pairs(rtg_buf, pool_buf)

    rtg["found"] = False
    rtg.loc[rtg.index[np.unique(rtg_i)], "found"] = True
    multi = pools["n_years"].values[pool_j] > 1
    rtg["found_2plus_years"] = False
    rtg.loc[rtg.index[np.unique(rtg_i[multi])], "found_2plus_years"] = True
    rtg["pool_ids"] = ""
    for i in np.unique(rtg_i):
        rtg.loc[rtg.index[i], "pool_ids"] = ",".join(str(p) for p in sorted(pools["pool_id"].values[pool_j[rtg_i == i]]))

    judged = rtg[rtg["inside_coverage"]]
    print(f"\nRTG layer: {len(rtg)} pools, {len(judged)} inside the Planet coverage (the denominator)")
    print(f"  found:                  {judged['found'].sum()} / {len(judged)} ({judged['found'].mean():.1%})")
    print(f"  found by a 2+ year pool: {judged['found_2plus_years'].sum()} / {len(judged)}")
    return rtg[["Name", "Source", "inside_coverage", "found", "found_2plus_years", "pool_ids"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stats", action="store_true", help="also write recurrence and pairwise tables")
    parser.add_argument("--rtg", action="store_true", help="also compare with the RTG layer")
    parser.add_argument("--input", default=STEP2_OUTPUT, help="folder of <year>/pools_<year>.gpkg")
    parser.add_argument("--out", default=OUT_DIR, help="output folder")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cores = read_cores(args.input)
    print(f"Wet cores in: {len(cores)}  winters: {sorted(set(cores['period']))}")

    pools = merge(cores)
    pools.to_file(out_dir / "pools_merged.gpkg", driver="GPKG")
    print(f"Merged pools: {len(pools)}  (seen in 2+ winters: {(pools['n_years'] > 1).sum()}, "
          f"same-year duplicates: {pools['same_year_duplicate'].sum()})")

    if args.stats:
        rec = recurrence_table(pools)
        rec.to_csv(out_dir / "recurrence_table.csv", index=False)
        print("\n" + rec.to_string(index=False))
        pair = pairwise_overlap(cores)
        pair.to_csv(out_dir / "pairwise_overlap.csv", index=False)
        print("\nRow = winter, column = % of the row winter's cores also seen in that winter")
        print(pair.to_string(index=False))

    if args.rtg:
        rtg_check(pools).to_csv(out_dir / "rtg_check.csv", index=False, encoding="utf-8-sig")

    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
