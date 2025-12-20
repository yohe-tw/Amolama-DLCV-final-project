# Final Project YOLO-v13 Finetuned Model Usage
## My Finetuned Model directory

My finetuned model is at
```
/mnt/gestalt/home/WillFu/dlcv/yolov13/runs/detect/train3/weights/best.pt
```

## Inference Example
You can try inference with the following command
```
# Inference on first 100 samples with YOLOv13n
python inference_hf_dataset.py --model yolov13n.pt --num-samples 100 --output results.json

# Inference on all samples
python inference_hf_dataset.py --model yolov13n.pt --num-samples -1 --output full_results.json

# Custom confidence threshold
python inference_hf_dataset.py --model yolov13s.pt --conf 0.3 --num-samples 50

# Start from specific index
python inference_hf_dataset.py --model yolov13n.pt --start-idx 500 --num-samples 200
```
You should also go check the file `inference_hf_dataset.py` to integrate the yolo-v13 inferencing into the full data pipeline.

## Visualization
If you want to check the bounding box visualization of the dataset, you can run
```
python visualize_dataset.py
# or if you want to specify the split, number of images and output dir
python visualize_dataset.py --split val --num-images 20 --output-dir ./my_viz
```