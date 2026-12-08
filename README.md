# Predicting Soil Grain Size Distributions from Images

Code for the Kaggle competition [Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos) (ended 2026-11-30): predict the cumulative grain size distribution of a soil sample from photos of its surface (weighted EMD).

**Best public LB: 15.985** (`submissions/v19_own.csv`, own code only). Final picks: `v19_own` + `v11_blend`.

## Approach

- **Resolution matters.** Train photos are downscaled to ~4.6 px/mm while test photos are native 13.9 / 19.5 px/mm, so images are resampled to a common px/mm (`src/prep_comp.py`).
- **Low-res CNN** (ConvNeXt-T, 4.5 px/mm) trained on competition + LUH Deep Granulometry + Photogranulometry data (`src/train.py`, `src/prep_dg.py`, `src/prep_pg.py`) — used for gravels (v1) and sands (4-seed v2_pg average).
- **High-res sand model** (13.9 px/mm, trained on Deep Granulometry fine) splits the <2 mm fraction (`src/predict_hires.py`, `src/combine.py`).
- **Own stereology** (multi-scale watershed, `src/stereo.py`, `src/stereo_calib.py`) with a resolution correction fitted on DG.
- **SAM ViT-L stone areas** for coarse points (`src/sam_stones.py`, `src/sam_calib.py`).
- **Texture ridge** (hand-crafted DoG/PSD/LBP/GLCM features, `src/texture.py`) for gravels.
- **Final blend** `src/blend_final.py`: routing and levels derived from data and labels (no hardcoded samples).

`reproduce_final.sh` rebuilds the final submission from raw data (GPU needed for training/SAM stages).

## Languages & tools

- **Languages:** Python 3.14 (managed with [uv](https://docs.astral.sh/uv/)), Jupyter Notebook (EDA, reference notebooks), Shell (`reproduce_final.sh`, `run_v1.sh`)
- **Deep learning:** PyTorch, torchvision, timm (ConvNeXt-T, DINOv2 features), Hugging Face Transformers (SAM ViT-L mask-generation pipeline), Accelerate
- **Computer vision / image processing:** OpenCV, scikit-image, Pillow
- **Data / ML:** NumPy, pandas, SciPy, scikit-learn, PyArrow, Matplotlib
- **APIs:** Kaggle API

## Layout

| Path | Contents |
|---|---|
| `src/` | all code (prep, training, stereology, SAM, texture, blends) |
| `runs/` | per-run predictions, OOF CSVs, logs and LB history (checkpoints in the release) |
| `submissions/` | every submission CSV (v1 to v19) |
| `notebooks/` | EDA notebook |
| `ref_notebooks/`, `ref_outputs/` | public Kaggle notebooks studied for reference, and their outputs |

## Not included

- Data (`data/`): competition files (`kaggle competitions download soil-grain-size-from-photos`), LUH Deep Granulometry (CC BY-NC 3.0, Coenen), Photogranulometry (CC BY 4.0, Kaggle `thunderdizzle/photogranulometry-soil-images-psd`). Sources and expected layout are listed at the top of `reproduce_final.sh`.
- Model checkpoints `runs/hires_v1*/full.pt` (4 x 111 MB) are attached to the GitHub release **models-v1**; download them back into `runs/<name>/full.pt`.

Environment: `uv sync` (see `pyproject.toml`, `uv.lock`).
