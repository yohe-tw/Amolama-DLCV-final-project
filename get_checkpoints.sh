#!/bin/bash

# This script sets the paths for model checkpoints used in the SAM plus inpainting pipeline.

# Modal SAM2 checkpoint
gdown 1VHUH6LCDZowW6h6otEszXkKr9D1WqjcO -O model_checkpoints/modal_sam_checkpoint.pth
# Amodal SAM2 checkpoint
gdown 1HUqlBoUCZ9jsYUekp-Ei_UDo2_N4IVvy -O model_checkpoints/amodal_sam_checkpoint.pth
# YOLOv13 checkpoint
gdown 1ppZZzL3l2x8dn-92yth0WcKfiVuWPQ37 -O model_checkpoints/yolo_checkpoint.pt