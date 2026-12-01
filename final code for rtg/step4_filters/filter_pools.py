"""
Remove pools on artificial surfaces. Each source votes "not a pool":
  greenhouse   Global-PCG-10 greenhouses >= 25% of the pool, or >= 30% of a 30 m ring around it
  osm          OSM building / parking / paved / port / greenhouse / solar >= 25%
  worldcover   WorldCover built-up >= 50%, in the pool and in the ring
  ml_building  Microsoft ML building >= 10%
  water        permanent OSM water (not intermittent / seasonal / wetland) >= 50%
  cropland     WorldCover cropland >= 50% of the pool
  industrial   OSM industrial / commercial / construction / works / wastewater site >= 50%
  road         OSM drivable road (at its real width; not tracks or paths) >= 25%
Verdict: any vote = drop · no vote = keep

Usage:  python filter_pools.py [--rtg]
Input:  step3_merge_years/output/pools_merged.gpkg, data/
Output: output/pools_votes.gpkg (all pools + votes), output/pools_clean.gpkg (keep)
"""
import argparse
import gzip
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
POOLS = ROOT / "step3_merge_years" / "output" / "pools_merged.gpkg"
OUT = Path(__file__).resolve().parent / "output"
CRS = "EPSG:2039"
RING_M = 30

T = dict(pcg=0.25, pcg_ring=0.30, osm=0.25, wc=0.50, wc_ring=0.50, ms=0.10, water=0.50, crop=0.50, industrial=0.50, road=0.25)

# half width in m per OSM road type (from the zip's variant B); tracks and paths are not here
ROAD_HALF_WIDTH = {"motorway": 15, "trunk": 12, "primary": 10, "secondary": 8, "tertiary": 6,
                   "motorway_link": 5, "trunk_link": 5, "primary_link": 5, "secondary_link": 5, "tertiary_link": 5,
                   "residential": 4, "unclassified": 4, "service": 3, "living_street": 3, "pedestrian": 3,
                   "busway": 4, "road": 4}

PAVED = ("asphalt", "concrete", "paved", "paving_stones", "sett", "concrete:plates", "concrete:lanes",
         "metal", "rubber", "tartan", "artificial_turf")


def tag(other, key):
    """Value of one key in OSM's other_tags text."""
    if not isinstance(other, str):
        return None
    k = f'"{key}"=>"'
    i = other.find(k)
    return None if i < 0 else other[i + len(k):other.find('"', i + len(k))]


def is_sealed(r):
    """True for OSM features with a sealed surface (same rules as the zip's evidence.py)."""
    o = r.other_tags
    if r.building or r.landuse in ("greenhouse_horticulture", "plant_nursery") or r.man_made == "solar_panel":
        return True
    if tag(o, "power") in ("plant", "generator") and "solar" in (tag(o, "generator:source") or tag(o, "plant:source") or ""):
        return True
    if r.amenity in ("parking", "parking_space") or r.aeroway in ("runway", "apron", "taxiway", "helipad"):
        return True
    if tag(o, "surface") in PAVED or tag(o, "area:highway"):
        return True
    return r.landuse == "port" or r.man_made in ("pier", "breakwater")


def is_industrial(r):
    """True for OSM industrial, commercial, construction and utility sites."""
    return (r.landuse in ("industrial", "commercial", "retail", "garages", "depot", "railway", "construction",
                          "brownfield", "landfill", "port")
            or r.amenity in ("fuel", "bus_station", "marketplace")
            or r.man_made in ("works", "silo", "bunker_silo", "wastewater_plant", "water_works", "storage_tank",
                              "reservoir_covered")
            or tag(r.other_tags, "power") == "substation")


def covered_share(pools, layer):
    """Share of each pool covered by the layer's polygons (capped at 1)."""
    hits = gpd.sjoin(pools[["geometry"]], layer[["geometry"]], predicate="intersects")
    if hits.empty:
        return pd.Series(0.0, index=pools.index)
    inter = pools.geometry.loc[hits.index].intersection(
        gpd.GeoSeries(layer.geometry.values[hits["index_right"]], index=hits.index, crs=CRS), align=False)
    share = inter.area.groupby(level=0).sum() / pools.geometry.area
    return share.reindex(pools.index).fillna(0).clip(upper=1)


def raster_share(pools, path, code):
    """Share of pixels equal to `code`, in each pool and in a ring around it."""
    inside, ring_share = np.zeros(len(pools)), np.zeros(len(pools))
    with rasterio.open(path) as src:
        geoms = pools.to_crs(src.crs).geometry.values
        rings = pools.geometry.buffer(RING_M).difference(pools.geometry).to_crs(src.crs).values
        for i, (g, rg) in enumerate(zip(geoms, rings)):
            w = from_bounds(*(rg if not rg.is_empty else g).bounds, transform=src.transform)
            win = Window(int(np.floor(w.col_off)), int(np.floor(w.row_off)), int(np.ceil(w.width)) + 2, int(np.ceil(w.height)) + 2)
            arr = src.read(1, window=win, boundless=True, fill_value=0)
            tr = src.window_transform(win)
            for shp, out in ((g, inside), (rg, ring_share)):
                if shp.is_empty:
                    continue
                m = ~geometry_mask([shp], arr.shape, tr, all_touched=True)
                if m.any():
                    out[i] = (arr[m] == code).mean()
    return inside, ring_share


def ms_buildings(pools):
    """Microsoft ML building footprints around the pools."""
    x0, y0, x1, y1 = pools.to_crs(4326).total_bounds
    geoms = []
    for f in sorted((DATA / "ms_buildings").glob("*.csv.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                g = json.loads(line)["geometry"]
                lon, lat = g["coordinates"][0][0]
                if x0 <= lon <= x1 and y0 <= lat <= y1:
                    geoms.append(shape(g))
    return gpd.GeoDataFrame(geometry=geoms, crs=4326).to_crs(CRS)


def permanent_water():
    """OSM water bodies, without those tagged intermittent / seasonal, and without wetlands."""
    w = gpd.read_file(DATA / "osm_water_tagged.gpkg").to_crs(CRS)
    t = w.other_tags.fillna("")
    temporary = t.str.contains('"intermittent"=>"yes"') | t.str.contains('"seasonal"=>"yes"') | (w.natural == "wetland")
    return gpd.GeoDataFrame(geometry=w[~temporary].geometry.make_valid().values, crs=CRS)


def roads():
    """OSM drivable roads as polygons, buffered by their half width."""
    hw = gpd.read_file(DATA / "osm_highways.gpkg")
    hw = hw[hw.highway.isin(ROAD_HALF_WIDTH)].to_crs(CRS)
    return gpd.GeoDataFrame(geometry=[g.buffer(ROAD_HALF_WIDTH[h], cap_style="flat")
                                      for g, h in zip(hw.geometry, hw.highway)], crs=CRS)


def votes(pools):
    """One True/False column per vote."""
    osm = gpd.read_file(DATA / "osm_artificial.gpkg").to_crs(CRS)
    cols = ["building", "landuse", "amenity", "aeroway", "man_made"]
    osm[cols] = osm[cols].fillna("")
    industrial = osm[[is_industrial(r) for r in osm.itertuples()]]
    industrial = gpd.GeoDataFrame(geometry=industrial.geometry.make_valid().values, crs=CRS)
    osm = osm[[is_sealed(r) for r in osm.itertuples()]]
    osm = gpd.GeoDataFrame(geometry=osm.geometry.make_valid().values, crs=CRS)
    print(f"  OSM sealed features: {len(osm):,}", flush=True)
    pcg, pcg_ring = raster_share(pools, DATA / "pcg_greenhouse_clipped.tif", 1)
    wc, wc_ring = raster_share(pools, DATA / "worldcover_clipped.tif", 50)
    crop, _ = raster_share(pools, DATA / "worldcover_clipped.tif", 40)
    ms = ms_buildings(pools)
    print(f"  ML buildings: {len(ms):,}", flush=True)
    return pd.DataFrame({
        "vote_greenhouse": (pcg >= T["pcg"]) | (pcg_ring >= T["pcg_ring"]),
        "vote_osm": covered_share(pools, osm).values >= T["osm"],
        "vote_worldcover": (wc >= T["wc"]) & (wc_ring >= T["wc_ring"]),
        "vote_ml_building": covered_share(pools, ms).values >= T["ms"],
        "vote_water": covered_share(pools, permanent_water()).values >= T["water"],
        "vote_cropland": crop >= T["crop"],
        "vote_industrial": covered_share(pools, industrial).values >= T["industrial"],
        "vote_road": covered_share(pools, roads()).values >= T["road"],
    }, index=pools.index)


def verdict(v):
    return np.where(v.any(axis=1), "drop", "keep")


def rtg_found(pools):
    """RTG pools inside the Planet coverage that touch a pool (4 m buffer)."""
    rtg = gpd.read_file(DATA / "rtg_layer_sept2026.gpkg").to_crs(CRS)
    cov = gpd.read_file(ROOT / "step1_depressions" / "output" / "planet_coverage.gpkg").to_crs(CRS).union_all()
    rtg = rtg[rtg.geometry.representative_point().within(cov)]
    hit = gpd.sjoin(gpd.GeoDataFrame(geometry=rtg.geometry.buffer(4)), gpd.GeoDataFrame(geometry=pools.geometry.buffer(4)),
                    predicate="intersects").index.unique()
    return len(hit), len(rtg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rtg", action="store_true", help="count RTG pools found before and after")
    p.add_argument("--input", default=POOLS)
    p.add_argument("--out", default=OUT)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pools = gpd.read_file(args.input).to_crs(CRS)
    pools["geometry"] = pools.geometry.make_valid()
    print(f"Pools in: {len(pools):,}", flush=True)

    v = votes(pools)
    pools = pd.concat([pools, v], axis=1)
    pools["verdict"] = verdict(v)
    clean = pools[pools.verdict != "drop"]
    pools.to_file(out / "pools_votes.gpkg", driver="GPKG")
    clean.to_file(out / "pools_clean.gpkg", driver="GPKG")

    print(v.sum().to_string())
    print(pools.verdict.value_counts().to_string())
    print(f"Clean pools: {len(clean):,}")
    if args.rtg:
        for name, g in (("before", pools), ("after", clean)):
            n, total = rtg_found(g)
            print(f"RTG found {name}: {n} / {total}")


if __name__ == "__main__":
    main()
