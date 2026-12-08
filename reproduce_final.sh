#!/bin/sh
# Rebuild the final submission (src/blend_final.py, no hardcoded samples or levels) from raw data, using only this repo's code.
#
# Data expected under data/:
#   competition files (kaggle competitions download soil-grain-size-from-photos, unzipped):
#     Training-All_Photos_updated/, Test_All_Photos/, Training_labels_updated.csv, ppm_updated.csv
#   external (CC BY-NC 3.0, LUH Deep Granulometry, Coenen):
#     external/deep_granulometry/FineAggregateData.zip, CoarseAggregateData.zip
#   external (CC BY 4.0, Photogranulometry, Plante St-Cyr et al. 2025; Kaggle 4.5 px/mm subset
#     thunderdizzle/photogranulometry-soil-images-psd, unzipped): external/photogranulometry/raw/
# Pretrained weights (timm convnext_tiny.fb_in22k_ft_in1k, SAM ViT-L) are read from the local HF cache.
# Steps 3-5 need a GPU; the whole run takes several hours.
set -e
cd "$(dirname "$0")"
PY="uv run --no-sync python -I -W ignore"
export HF_HUB_OFFLINE=1

# 1. resample photos to a common ground sampling distance (px/mm)
$PY src/prep_comp.py 4.5
$PY src/prep_comp.py 13.9
$PY src/prep_dg.py fine 4.5
$PY src/prep_dg.py coarse 4.5 0.9
$PY src/prep_dg.py fine 13.9
$PY src/prep_pg.py 4.5

# 2. low-res ConvNeXt (competition + Deep Granulometry, 5-fold grouped CV; test = fold mean)
$PY src/train.py --name v1_all --sources comp,dg_fine,dg_coarse --steps 2500 > runs/v1_all.log 2>&1

# 2b. same + Photogranulometry natural soils, four seeds (used for the sands only, see blend_final.py)
for SEED in 0 1 2 3; do
  NAME=v2_pg; [ $SEED != 0 ] && NAME=v2_pg_s$SEED
  $PY src/train.py --name $NAME --seed $SEED --sources comp,pg,dg_fine,dg_coarse       --src_weight comp:0.35,pg:0.35,dg_fine:0.15,dg_coarse:0.15 --steps 3000 > runs/$NAME.log 2>&1
done

# 3. high-res ConvNeXt for the within-2 mm split of sands (DG fine at 13.9 px/mm, full fit)
$PY src/train.py --name hires_v1 --gsd 13.9 --sources dg_fine --src_weight dg_fine:1 --crop 224 \
    --color gray --bs 32 --steps 2000 --folds 4 --full > runs/hires_v1.log 2>&1

# 4. combined CNN curve -> runs/combo_v1_test.csv
$PY src/combine.py runs/v1_all/test_cv_mean.csv runs/hires_v1/test_full.csv runs/combo_v1_test.csv
$PY src/combine.py runs/v2_pg/test_cv_mean.csv runs/hires_v1/test_full.csv runs/combo_v2pg_test.csv
for SEED in 1 2 3; do
  $PY src/combine.py runs/v2_pg_s$SEED/test_cv_mean.csv runs/hires_v1/test_full.csv runs/combo_v2pg_s${SEED}_test.csv
done

# 5. SAM stone masks -> raw coarse points (k = 1) -> runs/sam_coarse_raw_test.csv
$PY src/sam_stones.py > runs/sam_stones.log 2>&1
$PY src/sam_calib.py 1.0

# 6. own stereology (multi-scale watershed) on DG fine + test photos -> runs/stereo_all.csv
$PY src/stereo.py all > runs/stereo_all.log 2>&1

# 7. hand-crafted texture features + logit-PCA ridge -> runs/texture/test.csv
$PY src/texture.py

# 8. final blend: routing, levels and the stereology resolution correction derived in code
CNN_SAND=combo_v2pg_test.csv,combo_v2pg_s1_test.csv,combo_v2pg_s2_test.csv,combo_v2pg_s3_test.csv $PY src/blend_final.py
cp runs/blend_final_test.csv submissions/final_rebuilt.csv
echo "done: submissions/final_rebuilt.csv"
