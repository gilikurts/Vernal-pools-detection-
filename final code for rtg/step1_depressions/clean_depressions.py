"""
Clean the raw depressions: remove the Negev, sea, Kinneret, the 10 largest,
depressions >= 90% inside OSM obstacles, and those outside Planet coverage.

Input:  output/all_depressions.gpkg, data/ (boundaries, OSM layer)
Output: output/depressions_clean.gpkg
"""
import os
import zipfile
from pathlib import Path

import geopandas as gpd
import rasterio
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent
DATA = PIPELINE / "data"
OUT = HERE / "output"
INPUT = OUT / "all_depressions.gpkg"
OUTPUT = OUT / "depressions_clean.gpkg"
COVERAGE_CACHE = OUT / "planet_coverage.gpkg"
UNIFIED_OSM_LAYER = DATA / "osm_unified_filter_layer.gpkg"
# change to your folder
PLANET_RAW_ROOT = Path(os.environ.get("PLANET_RAW_ROOT", "/Volumes/ElementsData/menasim_volonteer/data/planet_raw"))
# winters whose Planet scenes define the coverage area; change to your winters
PLANET_PERIODS = ["2021-2022", "2022-2023", "2023-2024", "2024-2025", "2025-2026"]

NEGEV_LAT_CUTOFF = 31.3
LAND_BBOX = (34.0, 29.4, 36.0, 33.5)
N_LARGEST_TO_DROP = 10  # artifacts of our DEM; set to 0 for a different DEM
OSM_CONTAINMENT_FRAC = 0.90


def geographic_cleanup(gdf):
    """Keep land in Israel / West Bank north of the Negev; drop Kinneret and the 10 largest."""
    g =gdf.to_crs("EPSG:4326")

    lat = g.geometry.centroid.y.values
    north_of_negev = lat >= NEGEV_LAT_CUTOFF
    print(f"After Negev cut: {north_of_negev.sum()}", flush=True)

    israel = gpd.read_file(DATA / "israel_boundary.geojson").to_crs("EPSG:4326")
    west_bank = gpd.read_file(DATA / "palestine_boundary.geojson").to_crs("EPSG:4326")
    land = gpd.read_file(DATA / "ne_10m_land.geojson")
    minx, miny, maxx, maxy = LAND_BBOX
    land_union = land.cx[minx:maxx, miny:maxy].geometry.union_all()
    country_union = gpd.GeoSeries([israel.geometry.iloc[0], west_bank.geometry.iloc[0]], crs="EPSG:4326").union_all()
    valid_region = country_union.intersection(land_union)

    sub = g[north_of_negev]
    fully_within = sub.geometry.within(valid_region).values
    remainder = sub[~fully_within]
    straddle = remainder[remainder.geometry.intersects(valid_region).values]
    frac = straddle.geometry.intersection(valid_region).area.values / straddle.geometry.area.values
    keep_idx = set(sub.index[fully_within]) | set(straddle.index[frac > 0.5])
    print(f"After land/country check: {len(keep_idx)}", flush=True)

    lakes = gpd.read_file(DATA / "ne_10m_lakes.geojson")
    kinneret = lakes[lakes["name"] == "Sea of Galilee"].geometry.union_all()
    in_kinneret = set(g.loc[list(keep_idx)][g.loc[list(keep_idx)].geometry.intersects(kinneret)].index)
    keep_idx -= in_kinneret
    print(f"After Kinneret cut: {len(keep_idx)} (removed {len(in_kinneret)})", flush=True)

    out = gdf.loc[sorted(keep_idx)].copy()
    largest = out.assign(_a=out.geometry.area).nlargest(N_LARGEST_TO_DROP, "_a").index
    out = out.drop(index=largest)
    print(f"After dropping {N_LARGEST_TO_DROP} largest: {len(out)}", flush=True)
    return out


def _intersection_area_per_row(gdf, obstacles):
    """Area of each depression covered by obstacles."""
    obstacles = obstacles[["geometry"]]
    hits = gpd.sjoin(gdf[["geometry"]], obstacles, predicate="intersects", how="inner")
    if hits.empty:
        return gpd.pd.Series(0.0, index=gdf.index)
    dep_geom = gdf.geometry.loc[hits.index]
    obs_geom = gpd.GeoSeries(obstacles.geometry.loc[hits["index_right"]].values, index=hits.index, crs=gdf.crs)
    inter_area = dep_geom.intersection(obs_geom).area
    return inter_area.groupby(hits.index).sum().reindex(gdf.index, fill_value=0.0)


def drop_osm_contained(gdf):
    """Drop depressions >= 90% inside OSM water, buildings, greenhouses, industry or roads."""
    unified = gpd.read_file(UNIFIED_OSM_LAYER).to_crs(gdf.crs)

    covered = _intersection_area_per_row(gdf, unified)
    frac = (covered / gdf.geometry.area).clip(upper=1.0)
    keep = gdf[frac < OSM_CONTAINMENT_FRAC]
    print(f"After OSM containment filter (water/building/greenhouse/industrial/"
          f"construction/quarry/pool/road/waterway): {len(keep)} (removed {len(gdf) - len(keep)})", flush=True)
    return keep


def gather_scene_paths(raw_dir):
    """List every Planet scene in the folder."""
    paths = []
    jan_dir = raw_dir / "january_2025" / "PSScene"
    if jan_dir.exists():
        paths.extend(str(f) for f in jan_dir.glob("*_3B_AnalyticMS_SR*.tif"))
    for z in sorted(raw_dir.glob("Israeli_Coastal_Plain_*.zip")):
        try:
            with zipfile.ZipFile(z) as zf:
                names = zf.namelist()
        except Exception as e:
            print(f"  skip corrupt zip {z}: {e}", flush=True)
            continue
        for n in names:
            if n.endswith("_3B_AnalyticMS_SR.tif") or n.endswith("_3B_AnalyticMS_SR_clip.tif"):
                paths.append(f"/vsizip/{z}/{n}")
    return paths


def scene_wgs84_box(path):
    """Scene extent as a lon/lat box."""
    with rasterio.open(path) as ds:
        b = ds.bounds
        tr = Transformer.from_crs(ds.crs, "EPSG:4326", always_xy=True)
    lo1, la1 = tr.transform(b.left, b.bottom)
    lo2, la2 = tr.transform(b.right, b.top)
    return box(min(lo1, lo2), min(la1, la2), max(lo1, lo2), max(la1, la2))


def planet_coverage():
    """Area covered by all Planet scenes (saved to output/planet_coverage.gpkg)."""
    if COVERAGE_CACHE.exists():
        print(f"Using cached Planet coverage: {COVERAGE_CACHE}", flush=True)
        return gpd.read_file(COVERAGE_CACHE).geometry.iloc[0]

    boxes = []
    for period in PLANET_PERIODS:
        raw_dir = PLANET_RAW_ROOT / period
        if not raw_dir.exists():
            print(f"{period}: no raw data dir, skipping", flush=True)
            continue
        paths = gather_scene_paths(raw_dir)
        print(f"{period}: {len(paths)} scenes", flush=True)
        for p in paths:
            try:
                boxes.append(scene_wgs84_box(p))
            except Exception as e:
                print(f"  could not read {p}: {e}", flush=True)

    coverage = unary_union(boxes)
    gpd.GeoDataFrame(geometry=[coverage], crs="EPSG:4326").to_file(COVERAGE_CACHE, driver="GPKG")
    print(f"Saved Planet coverage: {COVERAGE_CACHE}", flush=True)
    return coverage


def clip_to_planet_coverage(gdf):
    """Drop depressions outside Planet coverage."""
    coverage = planet_coverage()
    gdf_wgs = gdf.to_crs("EPSG:4326")
    inside = gdf_wgs.geometry.centroid.intersects(coverage).values
    keep = gdf[inside]
    print(f"After Planet-coverage clip: {len(keep)} (removed {(~inside).sum()})", flush=True)
    return keep


def main():
    gdf = gpd.read_file(INPUT).reset_index(drop=True)
    print(f"Input: {len(gdf)}", flush=True)

    out = geographic_cleanup(gdf)
    out = drop_osm_contained(out)
    out = clip_to_planet_coverage(out)

    out.to_file(OUTPUT, driver="GPKG")
    print(f"Saved: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
