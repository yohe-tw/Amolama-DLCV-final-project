#!/bin/bash

# Inference Pipeline:
# 1. Bounding Box Prediction: YOLOv13
# 2. Mask Prediction: SAM2, Amodal SAM2
#    - Inpainting Mask: Amodal_SAM2(image, bounding box) - SAM2(image, inpainting mask)
#    - Total Layer Area: Amodal_SAM2(image, bounding box) \union SAM2(image, inpainting mask)
# 3. Inpainting: Not implemented yet, possible options: Stable Diffusion, LaMa, etc.
# 4. Post-processing: Cut out the LaMa inpainting output from the original image by the union of the amodal mask and the sam mask.

# IMPORTANT: 
# Before running this script, make sure you have downloaded the model checkpoints and test dataset by running:
#   bash get_checkpoints.sh
#   bash get_test_dataset.sh
# Also, ensure you have correctly set up all the environments by following the instructions in the create_env.md file.
# If you are not using conda, please adjust the environment activation commands accordingly (e.g. using miniconda or mamba).

YOLO_CHECKPOINT=model_checkpoints/yolo_checkpoint.pt
SAM_CHECKPOINT=model_checkpoints/modal_sam_checkpoint.pth
AMODAL_CHECKPOINT=model_checkpoints/amodal_sam_checkpoint.pth

test_image_dir="inputs"
output_dir="outputs"
bbox_prediction_dir="outputs/bbox_predictions"
mask_prediction_dir="outputs/mask_predictions"
lama_input_dir="outputs/lama_input"
lama_output_dir="outputs/lama_output"
final_output_dir="outputs/final_output"

mkdir -p $bbox_prediction_dir
mkdir -p $mask_prediction_dir
mkdir -p $lama_input_dir
mkdir -p $lama_output_dir
mkdir -p $final_output_dir

#######################################
# Stage 1: Bounding Box Prediction
#######################################
echo "=========================================="
echo "Stage 1: Bounding Box Prediction (YOLOv13)"
echo "=========================================="

# Activate yolov13 environment and run inference
micromamba run -n yolov13 python yolov13/inference/inference_dir.py \
    --input_dir "$test_image_dir" \
    --output_dir "$bbox_prediction_dir" \
    --model "$YOLO_CHECKPOINT" \
    --conf 0.3 \
    --iou 0.45 \
    --class-agnogtic-iou-threshold 0.7  # higher IoU threshold for class-agnostic NMS to aviod too much drop in detection rate

echo "✓ Bounding box prediction completed"
echo ""

#######################################
# Stage 2: Mask Prediction
#######################################
echo "=========================================="
echo "Stage 2: Mask Prediction (SAM2 + Amodal SAM2)"
echo "=========================================="

# Activate sam2 environment and run mask prediction
micromamba run -n sam2 python sam_finetune_pipeline/mask_prediction.py \
    --input_dir "$test_image_dir" \
    --bbox_dir "$bbox_prediction_dir" \
    --output_dir "$mask_prediction_dir" \
    --lama_output_dir "$lama_input_dir" \
    --sam_checkpoint "$SAM_CHECKPOINT" \
    --amodal_checkpoint "$AMODAL_CHECKPOINT" \
    --amodal_threshold 0.5 \
    --sam_threshold 0.5 \
    --refine_times 1 \
    --fragment_threshold 0.05 \
    --background_threshold 0.95 \
    --dilation_radius 32 \
    --closing_radius 64 \
    --blur_radius 0

echo "✓ Mask prediction completed"
echo ""

#######################################
# Stage 3: Inpainting (Inference LaMa inpainting model for now)
#######################################
echo "=========================================="
echo "Stage 3: Inpainting (Inference LaMa inpainting model for now)"
echo "=========================================="

lama_input_dir_abs=$(realpath "$lama_input_dir")
lama_output_dir_abs=$(realpath "$lama_output_dir")

cd lama
export TORCH_HOME=$(pwd) && export PYTHONPATH=$(pwd)
micromamba run -n lama python3 bin/predict.py \
    model.path=$(pwd)/big-lama \
    indir="$lama_input_dir_abs" \
    outdir="$lama_output_dir_abs"
cd ..

echo "✓ Inpainting completed"
echo ""

#######################################
# Stage 4: Post-processing
#######################################
echo "=========================================="
echo "Stage 4: Post-processing"
echo "=========================================="

conda run -n lama python sam_finetune_pipeline/ld_post_processing.py \
    --lama_output_dir "$lama_output_dir" \
    --mask_prediction_dir "$mask_prediction_dir" \
    --output_dir "$final_output_dir"

echo "=========================================="
echo "Pipeline completed! Final outputs are saved in: $final_output_dir"
echo "=========================================="
