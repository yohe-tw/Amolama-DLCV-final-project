# SAM + LaMa Inpainting Pipeline — Layer Decomposition

🔧 Short, focused instructions and overview for running the inference pipeline and getting checkpoints.

---

## Overview ✅
This repository provides an **inference pipeline** that decomposes a single input image into a sequence of layers using:

1. Bounding box detection (YOLOv13)
2. Mask prediction (SAM2 + Amodal SAM2) → produces SAM & amodal masks and inpainting masks
3. Inpainting (LaMa) on the inpainting masks
4. Post-processing: cut LaMa outputs by the union of the amodal + SAM masks → final layer images

> Note: For the purposes of running inference, **ignore** the evaluation framework and related files (`uv.lock`, `src/`, `test/`, `eval.py`) as described in `README_backup.md`.

---

## Quickstart — Prerequisites ⚙️

1. Clone repository (submodules recommended):

```bash
git clone --recurse-submodules https://github.com/DLCV-Fall-2025/final-project-challenge-2-dontlickcatviolently.git
```

2. Create the recommended conda environments (see `create_env.md`):
- `yolov13` — YOLOv13 inference
- `sam2` — SAM2 inference & finetuning
- `lama` — LaMa inpainting
- Optional: `LayerD` environment for additional tools

3. Download checkpoints and test images:

```bash
bash get_checkpoints.sh   # downloads model_checkpoints/*.pth/.pt
bash get_test_dataset.sh  # downloads test images to `inputs/`
```

---

## One-command: run the whole inference pipeline ▶️

Make sure the envs and checkpoints are prepared (see above), then run:

```bash
bash sam_plus_inpainting_pipeline.sh
```

This script runs four stages in order: 
- Stage 1 — YOLOv13 bbox detection → `outputs/bbox_predictions/`
- Stage 2 — SAM2 + Amodal SAM2 mask prediction → `outputs/mask_predictions/` and LaMa input masks in `outputs/lama_input/`
- Stage 3 — LaMa inpainting → `outputs/lama_output/`
- Stage 4 — Post-processing (cut by union mask) → `outputs/final_output/`

Notes:
- The script uses `conda run -n <env>` to isolate stages. Adjust commands if you use a different env manager.
- Checkpoint file paths are set at the top of the script (`model_checkpoints/`)

---

## Run stages individually (examples) 🔧

Stage 1 — YOLOv13 (bbox detection):
```bash
conda run -n yolov13 python yolov13/inference/inference_dir.py \
  --input_dir inputs \
  --output_dir outputs/bbox_predictions \
  --model model_checkpoints/yolo_checkpoint.pt \
  --conf 0.3 --iou 0.45
```

Stage 2 — Mask prediction (SAM2 + Amodal):
```bash
conda run -n sam2 python sam_finetune_pipeline/mask_prediction.py \
  --input_dir inputs \
  --bbox_dir outputs/bbox_predictions \
  --output_dir outputs/mask_predictions \
  --lama_output_dir outputs/lama_input \
  --sam_checkpoint model_checkpoints/modal_sam_checkpoint.pth \
  --amodal_checkpoint model_checkpoints/amodal_sam_checkpoint.pth
```
Important optional flags: `--amodal_threshold`, `--sam_threshold`, `--refine_times`, `--fragment_threshold`, `--background_threshold`, `--dilation_radius`, `--closing_radius`, `--blur_radius`

Stage 3 — LaMa inpainting:
```bash
# from repo root
cd lama
# ensure big-lama models are downloaded (see create_env.md)
conda run -n lama python3 bin/predict.py model.path=$(pwd)/big-lama indir=/abs/path/to/outputs/lama_input outdir=/abs/path/to/outputs/lama_output
cd -
```

Stage 4 — Post-processing:
```bash
conda run -n lama python sam_finetune_pipeline/ld_post_processing.py \
  --lama_output_dir outputs/lama_output \
  --mask_prediction_dir outputs/mask_predictions \
  --output_dir outputs/final_output
```

---

## Outputs 📁
- `outputs/bbox_predictions/` — YOLOv13 detection JSONs
- `outputs/mask_predictions/<image_basename>/` — `*_sam_mask.png`, `*_amodal_mask.png`, `*_inpainting_mask.png` and LaMa mask files
- `outputs/lama_output/` — LaMa inpainting results: `{image_name}_mask###.png`
- `outputs/final_output/` — Final layer cutouts (RGBA) by union mask

---

## Finetuning SAM2 (where to look) ✍️
The `sam_finetune_pipeline/` directory contains the training utilities and a README with details:

- `sam_finetune_pipeline/README.md` — full instructions for fine-tuning, config examples, dataset format, and tips
- `sam_finetune_pipeline/config/sam_finetune.yaml` — training configuration
- `sam_finetune_pipeline/train/train.py` — training entry point

If you want to fine-tune or adapt the SAM model, `cd sam_finetune_pipeline/` and follow its README and `requirements.txt`.

---

## Implementation notes & heuristics 💡
- Mask prediction uses both a standard SAM2 model and an amodal SAM2 model. The inpainting mask = max(amodal_mask - sam_mask, 0).
- `mask_prediction.py` includes heuristics for small-fragment filtering, background detection (add full-image background mask if missing), and refinement steps.
- Post-processing pastes LaMa inpainted content into an RGBA image using the union (Amodal ∪ SAM) mask.
- If a bbox file is missing for an input image, `mask_prediction.py` will skip that image and print a warning.

---

## Troubleshooting & tips ⚠️
- Device auto-detects CUDA. Force a device with `--device cuda` or `--device cpu` where supported.
- Out-of-memory: reduce concurrency or use a smaller SAM variant. For inference, process images one-by-one.
- LaMa: ensure `lama/big-lama` models exist and are readable by the `lama` env.

---

## Citation & LICENSE
- If you use SAM in your work, cite the Segment Anything paper (see `sam_finetune_pipeline/README.md`).
- Dependencies (SAM, LaMa, YOLO implementations, etc.) follow their respective licenses.

---

If you want, I can:
- Add a short CPU-only example and minimal reproducible commands, or
- Create a trimmed `README-short.md` with only the essentials for quick testing.

---

*Generated by GitHub Copilot.*
