# Vernal pools — final code for RTG

Finds candidate winter pools in Israel's coastal plain: low spots in the ground (DEM) that are wet
in winter and dry in summer in Planet satellite images (3 m), winters 2021-22 to 2025-26.

**Result:** 175 likely pools that are not in RTG's layer → `step7_results/output/winter_pools.gpkg`, layer `final_pools`.

## How to run

1. Install: `pip install geopandas rasterio shapely pandas numpy scipy scikit-learn torch open_clip_torch huggingface_hub pillow`
2. Open `run.py`, choose the steps at the top (`STEPS`), press Run.

## The steps

| step | folder | what it does |
|---|---|---|
| 1 | `step1_depressions/` | finds low spots in the DEM |
| 2 | `step2_planet/` | checks each low spot in Planet: wet in winter, dry in summer |
| 3 | `step3_merge_years/` | joins the same pool across winters |
| 4 | `step4_filters/` | removes pools on roofs, roads, greenhouses, industry, fields, permanent water |
| 5 | `step5_tags/` | adds tags: zone, nature reserve, zoned for building (removes nothing) |
| 6 | `step6_review/` | satellite picture per pool; a person labels 200, a model learns and labels the rest |
| 7 | `step7_results/` | final layer and numbers |

## Results (`step7_results/output/summary.csv`)

| after step | pools | RTG pools found (of 109) |
|---|---|---|
| 3 merge winters | 22,851 | 40 |
| 4 filters | 2,294 | 27 |
| seen in 2+ winters | 602 | 22 |
| 6 pool option | 195 | 21 |
| final: not in RTG | 175 | — |

Step 6 model: right on 86% of the labeled pictures (RemoteCLIP alone: 67%).

## Before running on your data

**Step 1** (`step1_depressions/`) — only for a new area or new images:
- New area: set `DEM` in `run.py`.
- In `clean_depressions.py`, edit the lines marked with a comment:
  - `PLANET_RAW_ROOT`: the folder of your Planet images (one subfolder per winter, e.g. `2026-2027/`)
  - `PLANET_PERIODS`: your winters
  - `N_LARGEST_TO_DROP = 0` if you use a different DEM
- With new images, delete `output/planet_coverage.gpkg` (it stores the area of the old images).

**Step 2** (`step2_planet/scripts/`):
- In `01_extract_ndwi.py`, set `PLANET_RAW_ROOT` to the same Planet folder.
- Set `WINTERS` in `run.py`.

**Step 6:** open `step6_review/review.html` in a browser, label the pictures, press Save,
put `labels.csv` in `step6_review/`, and run step 6 again.

## Good to know

- Each winter is compared to the summer after it (July-August), so a winter's results come only after August.
- Wet = NDWI at least 0.10 above summer and above -0.20, on 3+ dates, 10+ pixels.
- The raw Planet images no longer exist. Step 2 can only be rerun from `step2_planet/cache` (~142 GB).
- Step 1 also writes `vernal_pool_candidates.gpkg` (size/depth/shape filter), but it isn't used.
- Reference layer: `data/rtg_layer_sept2026.gpkg` (RTG, Sept 2026, 163 pools, 109 inside the image area).
- Step 6 pictures: Esri World Imagery (Esri, Maxar, Earthstar Geographics) — undated, mostly summer.
- Step 6 model: RemoteCLIP (Liu et al. 2023), downloaded on first run.
- `docs/previous_report_2026-11/`: the earlier report (Nov 2026), to be rewritten.
- `extras/claude_skill/`: a Claude skill about the earlier results.
