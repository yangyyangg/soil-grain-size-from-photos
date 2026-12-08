#!/bin/sh
# v1 comparison: competition + Deep Granulometry vs competition only (5-fold, grouped)
cd "$(dirname "$0")"
uv run --no-sync python -I src/train.py --name v1_all --sources comp,dg_fine,dg_coarse --steps 2500 > runs/v1_all.log 2>&1
uv run --no-sync python -I src/train.py --name v1_comp --sources comp --src_weight comp:1 --steps 2500 > runs/v1_comp.log 2>&1
echo "ALL DONE"
