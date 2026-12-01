# Vernal Pool Detection Pipeline

Vernal pools are seasonal freshwater habitats that fill in winter and dry out completely in summer,
home to amphibians and crustaceans whose life cycles depend on them. They are small, short-lived and
fast disappearing under development, so many are still unmapped.

This pipeline detects ephemeral winter pools (vernal pools) in Israel's Coastal Plain from
Planet satellite imagery (3 m/pixel), across 5 winters (2021-22 to 2025-26),
to help the Israel Nature and Parks Authority (INPA) find new sites for field
verification. Code: [`final code for rtg/`](final%20code%20for%20rtg/) — run everything from `run.py`.

## How it works

1. **Depressions** — low spots in a DEM, contour-tree method (Wu et al. 2015).
2. **Wetness** — per depression, Planet NDWI on each winter date vs. its dry
   summer baseline. A pool = 10+ contiguous pixels that rise ≥ 0.10 above
   summer (and stay > -0.20) on 3+ winter dates.
3. **Merge years** — cores touching within 6 m are one pool.
4. **Filters** — remove pools on greenhouses (Global-PCG-10), buildings (OSM,
   Microsoft ML footprints), built-up land and cropland (ESA WorldCover),
   roads, industrial sites and permanent water (OSM). Any one source removes a pool.
5. **Tags** — planning zone, nature reserve, zoned for development (nothing removed).
6. **Review** — for pools seen in 2+ winters: high-res Esri image per pool,
   200 labeled by a person, a model (RemoteCLIP features + logistic regression)
   trained on them screens the rest.
7. **Results** — likely pools not in the INPA layer.

## Results (2026-12-01)

| After step | Pools | INPA pools found (of 109) |
|---|---|---|
| 3 — merged across years | 22,851 | 40 |
| 4 — filters | 2,294 | 27 |
| seen in 2+ winters | 602 | 22 |
| 6 — pool option | 195 | 21 |
| **final: not in INPA layer** | **175** | — |

Step 6 model on the 200 labels (5-fold cross-validation): accuracy 86%,
precision 89%, recall 79% (RemoteCLIP alone: 67%).

![NDWI time series of one vernal pool over two winters](final%20code%20for%20rtg/docs/readme_pool_timeseries.png)

## Data

Planet PlanetScope · INPA vernal pool layer (Sept 2026) · OpenStreetMap ·
ESA WorldCover 2021 · Global-PCG-10 · Microsoft ML Building Footprints ·
iplan district plans · Esri World Imagery (review only) · RemoteCLIP (Liu et al. 2023).
Large files (`*.gpkg`, `*.tif`, the NDWI cache) are not in git.
