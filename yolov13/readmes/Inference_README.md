# YOLOv13 Inference Guide - PicCollage Element Detection

This guide provides comprehensive instructions for performing inference using the finetuned YOLOv13 model for detecting PicCollage design elements. The model detects 5 types of elements: SvgElement, TextElement, ImageElement, ColoredBackground, and SvgMaskElement.

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Model Information](#model-information)
- [Installation](#installation)
- [Inference Methods](#inference-methods)
  - [1. Single Image Inference](#1-single-image-inference)
  - [2. Batch Image Inference](#2-batch-image-inference)
  - [3. HuggingFace Dataset Inference](#3-huggingface-dataset-inference)
  - [4. Video Inference](#4-video-inference)
  - [5. Real-time Webcam Inference](#5-real-time-webcam-inference)
- [Python API Usage](#python-api-usage)
- [Output Formats](#output-formats)
- [Advanced Usage](#advanced-usage)
- [Integration Examples](#integration-examples)
- [Troubleshooting](#troubleshooting)

---

## 🚀 Quick Start

```bash
# Basic inference on a single image
python -m ultralytics predict model=yolov13n.pt source=path/to/image.jpg

# Or using the Python API
from ultralytics import YOLO
model = YOLO('yolov13n.pt')
results = model('path/to/image.jpg')
```

---

## 📊 Model Information

### Available Models

| Model | Size | Parameters | Speed (ms) | mAP50 | Use Case |
|-------|------|------------|-----------|--------|----------|
| `yolov13n.pt` | 3.2 MB | 3.0M | 1.1 | TBD | Fast inference, resource-constrained |
| `yolov13s.pt` | 11.2 MB | 11.1M | 2.4 | TBD | Balanced speed/accuracy |
| `yolov13m.pt` | 25.9 MB | 25.8M | 5.7 | TBD | Higher accuracy |
| `yolov13l.pt` | 53.2 MB | 53.0M | 11.4 | TBD | Production deployments |
| `yolov13x.pt` | 97.9 MB | 97.5M | 21.3 | TBD | Maximum accuracy |

### Detected Classes

```python
CLASS_NAMES = {
    0: 'SvgElement',          # SVG vector graphics
    1: 'TextElement',         # Text components
    2: 'ImageElement',        # Raster images
    3: 'ColoredBackground',   # Background elements
    4: 'SvgMaskElement'       # SVG masks
}
```

### Model Specifications

- **Input Size**: 640x640 (default, auto-resized)
- **Framework**: YOLOv13 (Ultralytics)
- **Task**: Object Detection
- **Training Dataset**: PicCollage Design Elements
- **Output Format**: YOLO format (normalized bounding boxes)

---

## 🔧 Installation

### Prerequisites

```bash
# Python 3.8+ required
python --version

# GPU support (optional but recommended)
nvidia-smi  # Check CUDA availability
```

### Install Dependencies

```bash
# Clone repository (if not already done)
git clone https://github.com/iMoonLab/yolov13.git
cd yolov13

# Install required packages
pip install -r requirements.txt

# Or install individually
pip install ultralytics torch torchvision pillow opencv-python datasets tqdm
```

### Verify Installation

```bash
# Test model loading
python -c "from ultralytics import YOLO; model = YOLO('yolov13n.pt'); print('Model loaded successfully!')"
```

---

## 🎯 Inference Methods

### 1. Single Image Inference

#### Command Line

```bash
# Basic inference
yolo detect predict model=yolov13n.pt source=image.jpg

# With custom confidence threshold
yolo detect predict model=yolov13n.pt source=image.jpg conf=0.3

# Save results to specific directory
yolo detect predict model=yolov13n.pt source=image.jpg project=results name=exp1

# Additional options
yolo detect predict \
    model=yolov13n.pt \
    source=image.jpg \
    conf=0.25 \           # Confidence threshold
    iou=0.45 \            # NMS IoU threshold
    imgsz=640 \           # Image size
    save=True \           # Save annotated images
    save_txt=True \       # Save labels as txt
    save_conf=True        # Save confidence in labels
```

#### Python Script

```python
from ultralytics import YOLO
from PIL import Image

# Load model
model = YOLO('yolov13n.pt')

# Run inference
results = model('image.jpg', conf=0.25)

# Process results
for result in results:
    # Get bounding boxes
    boxes = result.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
    confidences = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy()
    
    # Print detections
    for box, conf, cls_id in zip(boxes, confidences, class_ids):
        print(f"Class: {int(cls_id)}, Confidence: {conf:.2f}, Box: {box}")
    
    # Save annotated image
    result.save('result.jpg')
    
    # Display image (optional)
    result.show()
```

### 2. Batch Image Inference

#### Directory of Images

```bash
# Inference on all images in a folder
yolo detect predict model=yolov13n.pt source=path/to/images/

# With wildcard pattern
yolo detect predict model=yolov13n.pt source="images/*.jpg"
```

#### Python Batch Processing

```python
from ultralytics import YOLO
from pathlib import Path
import json

model = YOLO('yolov13n.pt')

# Get all images
image_dir = Path('path/to/images')
image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))

results_data = []

for img_path in image_files:
    # Run inference
    results = model(str(img_path), conf=0.25, verbose=False)
    
    # Extract detections
    for result in results:
        detections = []
        boxes = result.boxes
        
        if boxes is not None:
            for i in range(len(boxes)):
                detection = {
                    'class_id': int(boxes.cls[i]),
                    'confidence': float(boxes.conf[i]),
                    'bbox': boxes.xyxy[i].tolist()
                }
                detections.append(detection)
        
        results_data.append({
            'image': img_path.name,
            'detections': detections
        })

# Save results
with open('batch_results.json', 'w') as f:
    json.dump(results_data, f, indent=2)

print(f"Processed {len(image_files)} images")
```

### 3. HuggingFace Dataset Inference

Use the provided `inference_hf_dataset.py` script for direct inference on the HuggingFace dataset:

```bash
# Inference on first 100 samples
python inference_hf_dataset.py \
    --model yolov13n.pt \
    --num-samples 100 \
    --output results.json

# Inference on all samples
python inference_hf_dataset.py \
    --model yolov13n.pt \
    --num-samples -1 \
    --output full_results.json

# Custom confidence threshold
python inference_hf_dataset.py \
    --model yolov13s.pt \
    --conf 0.3 \
    --iou 0.5 \
    --num-samples 500

# Specific dataset split
python inference_hf_dataset.py \
    --model yolov13n.pt \
    --split validation \
    --num-samples 200

# Start from specific index
python inference_hf_dataset.py \
    --model yolov13n.pt \
    --start-idx 1000 \
    --num-samples 500
```

**Output Format**: Results are saved as JSON with YOLO format coordinates (normalized):

```json
{
  "metadata": {
    "model": "yolov13n.pt",
    "total_images": 100,
    "total_detections": 450,
    "conf_threshold": 0.25,
    "class_names": ["SvgElement", "TextElement", ...]
  },
  "results": [
    {
      "sample_id": 0,
      "num_detections": 5,
      "detections": [
        {
          "class_id": 0,
          "class_name": "SvgElement",
          "confidence": 0.87,
          "bbox": {
            "x_center": 0.523,
            "y_center": 0.412,
            "width": 0.145,
            "height": 0.089
          }
        }
      ]
    }
  ]
}
```

### 4. Video Inference

```bash
# Video file inference
yolo detect predict model=yolov13n.pt source=video.mp4

# Save output video
yolo detect predict model=yolov13n.pt source=video.mp4 save=True

# Specify output directory
yolo detect predict \
    model=yolov13n.pt \
    source=video.mp4 \
    project=video_results \
    name=exp1
```

#### Python Video Processing

```python
from ultralytics import YOLO
import cv2

model = YOLO('yolov13n.pt')

# Process video
results = model('video.mp4', stream=True)

# Or manual frame-by-frame processing
cap = cv2.VideoCapture('video.mp4')

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run inference
    results = model(frame, verbose=False)
    
    # Get annotated frame
    annotated = results[0].plot()
    
    # Display or save
    cv2.imshow('YOLOv13', annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### 5. Real-time Webcam Inference

```bash
# Webcam inference (source 0 = default camera)
yolo detect predict model=yolov13n.pt source=0

# External camera
yolo detect predict model=yolov13n.pt source=1
```

#### Python Webcam Script

```python
from ultralytics import YOLO
import cv2

model = YOLO('yolov13n.pt')

# Open webcam
cap = cv2.VideoCapture(0)

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run inference
    results = model(frame, conf=0.3, verbose=False)
    
    # Get annotated frame
    annotated = results[0].plot()
    
    # Display
    cv2.imshow('YOLOv13 Real-time Detection', annotated)
    
    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## 💻 Python API Usage

### Basic Usage

```python
from ultralytics import YOLO

# Load model
model = YOLO('yolov13n.pt')

# Single prediction
results = model('image.jpg')

# Batch prediction
results = model(['img1.jpg', 'img2.jpg', 'img3.jpg'])

# From PIL Image
from PIL import Image
img = Image.open('image.jpg')
results = model(img)

# From numpy array
import numpy as np
img = np.array(Image.open('image.jpg'))
results = model(img)
```

### Advanced Result Processing

```python
from ultralytics import YOLO
import json

model = YOLO('yolov13n.pt')
results = model('image.jpg', conf=0.25, iou=0.45)

for result in results:
    # Original image shape
    orig_shape = result.orig_shape
    
    # Boxes object
    boxes = result.boxes
    
    if boxes is not None:
        # Extract data
        xyxy = boxes.xyxy.cpu().numpy()      # [x1, y1, x2, y2]
        xywh = boxes.xywh.cpu().numpy()      # [x_center, y_center, w, h]
        xyxyn = boxes.xyxyn.cpu().numpy()    # normalized [x1, y1, x2, y2]
        xywhn = boxes.xywhn.cpu().numpy()    # normalized [x_center, y_center, w, h]
        conf = boxes.conf.cpu().numpy()      # confidence
        cls = boxes.cls.cpu().numpy()        # class
        
        # Convert to dictionary
        detections = []
        for i in range(len(boxes)):
            detection = {
                'class_id': int(cls[i]),
                'class_name': model.names[int(cls[i])],
                'confidence': float(conf[i]),
                'bbox_xyxy': xyxy[i].tolist(),
                'bbox_xywh': xywh[i].tolist(),
                'bbox_normalized_xyxy': xyxyn[i].tolist(),
                'bbox_normalized_xywh': xywhn[i].tolist()
            }
            detections.append(detection)
        
        # Save to JSON
        with open('detections.json', 'w') as f:
            json.dump(detections, f, indent=2)
    
    # Save annotated image
    result.save('annotated.jpg')
    
    # Get annotated image as array
    annotated = result.plot()
```

### Custom Visualization

```python
from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO('yolov13n.pt')
results = model('image.jpg')

# Load original image
img = cv2.imread('image.jpg')

# Define colors for each class
colors = {
    0: (255, 0, 0),      # Blue - SvgElement
    1: (0, 255, 0),      # Green - TextElement
    2: (0, 0, 255),      # Red - ImageElement
    3: (255, 255, 0),    # Cyan - ColoredBackground
    4: (255, 0, 255)     # Magenta - SvgMaskElement
}

for result in results:
    boxes = result.boxes
    if boxes is not None:
        for box in boxes:
            # Extract coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            
            # Get color
            color = colors.get(cls_id, (255, 255, 255))
            
            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{model.names[cls_id]}: {conf:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1-20), (x1+w, y1), color, -1)
            cv2.putText(img, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

# Save result
cv2.imwrite('custom_annotated.jpg', img)
```

---

## 📤 Output Formats

### 1. YOLO Format (TXT)

```bash
# Generate YOLO format labels
yolo detect predict model=yolov13n.pt source=images/ save_txt=True
```

Output file format (`labels/image.txt`):
```
0 0.523 0.412 0.145 0.089 0.87
1 0.234 0.678 0.098 0.123 0.92
# class_id x_center y_center width height confidence
```

### 2. JSON Format

```python
import json
from ultralytics import YOLO

model = YOLO('yolov13n.pt')
results = model('image.jpg')

output = {
    'image': 'image.jpg',
    'detections': []
}

for result in results:
    boxes = result.boxes
    if boxes is not None:
        for i in range(len(boxes)):
            detection = {
                'class_id': int(boxes.cls[i]),
                'class_name': model.names[int(boxes.cls[i])],
                'confidence': float(boxes.conf[i]),
                'bbox': {
                    'x_center': float(boxes.xywhn[i][0]),
                    'y_center': float(boxes.xywhn[i][1]),
                    'width': float(boxes.xywhn[i][2]),
                    'height': float(boxes.xywhn[i][3])
                }
            }
            output['detections'].append(detection)

with open('output.json', 'w') as f:
    json.dump(output, f, indent=2)
```

### 3. CSV Format

```python
import csv
from ultralytics import YOLO

model = YOLO('yolov13n.pt')
results = model('image.jpg')

with open('detections.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['image', 'class_id', 'class_name', 'confidence', 'x1', 'y1', 'x2', 'y2'])
    
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                writer.writerow([
                    'image.jpg',
                    int(boxes.cls[i]),
                    model.names[int(boxes.cls[i])],
                    float(boxes.conf[i]),
                    x1, y1, x2, y2
                ])
```

---

## 🔬 Advanced Usage

### Custom Inference Parameters

```python
from ultralytics import YOLO

model = YOLO('yolov13n.pt')

results = model.predict(
    source='image.jpg',
    conf=0.25,          # Confidence threshold
    iou=0.45,           # NMS IoU threshold
    imgsz=640,          # Image size
    half=False,         # FP16 inference
    device='cuda:0',    # Device (cuda:0, cpu, mps)
    max_det=300,        # Maximum detections per image
    augment=False,      # Use test-time augmentation
    agnostic_nms=False, # Class-agnostic NMS
    classes=None,       # Filter by class: [0, 2, 3]
    retina_masks=False, # High-res masks
    embed=None,         # Return feature embeddings
    show=False,         # Display results
    save=True,          # Save results
    save_txt=False,     # Save labels as txt
    save_conf=False,    # Save confidence in labels
    save_crop=False,    # Save cropped detections
    hide_labels=False,  # Hide labels in plots
    hide_conf=False,    # Hide confidence in plots
    vid_stride=1,       # Video frame stride
    line_width=None,    # Bounding box line width
    visualize=False,    # Visualize model features
    project='runs/detect',  # Save directory
    name='exp',         # Experiment name
    exist_ok=False,     # Overwrite existing project
)
```

### Filter Detections by Class

```python
from ultralytics import YOLO

model = YOLO('yolov13n.pt')

# Only detect TextElement (class 1) and ImageElement (class 2)
results = model('image.jpg', classes=[1, 2])

# Process filtered results
for result in results:
    boxes = result.boxes
    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0])
            print(f"Detected: {model.names[cls_id]}")
```

### Batch Inference with Progress Bar

```python
from ultralytics import YOLO
from pathlib import Path
from tqdm import tqdm

model = YOLO('yolov13n.pt')

image_dir = Path('images/')
image_files = list(image_dir.glob('*.jpg'))

all_results = []

for img_path in tqdm(image_files, desc="Processing"):
    results = model(str(img_path), verbose=False)
    all_results.append(results)

print(f"Processed {len(all_results)} images")
```

### Multi-GPU Inference

```python
from ultralytics import YOLO

# Specify GPU
model = YOLO('yolov13n.pt')
results = model('image.jpg', device='cuda:0')

# Or use multiple GPUs with batch processing
results = model(['img1.jpg', 'img2.jpg'], device=[0, 1])
```

### Export to Different Formats

```bash
# Export to ONNX
yolo export model=yolov13n.pt format=onnx

# Export to TensorRT
yolo export model=yolov13n.pt format=engine device=0

# Export to TFLite
yolo export model=yolov13n.pt format=tflite

# Export to CoreML
yolo export model=yolov13n.pt format=coreml
```

---

## 🔗 Integration Examples

### Flask REST API

```python
from flask import Flask, request, jsonify
from ultralytics import YOLO
from PIL import Image
import io

app = Flask(__name__)
model = YOLO('yolov13n.pt')

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    # Load image
    file = request.files['image']
    image = Image.open(io.BytesIO(file.read()))
    
    # Run inference
    results = model(image, conf=0.25)
    
    # Extract detections
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for i in range(len(boxes)):
                detection = {
                    'class_id': int(boxes.cls[i]),
                    'class_name': model.names[int(boxes.cls[i])],
                    'confidence': float(boxes.conf[i]),
                    'bbox': boxes.xyxy[i].tolist()
                }
                detections.append(detection)
    
    return jsonify({'detections': detections})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

**Usage:**
```bash
curl -X POST -F "image=@test.jpg" http://localhost:5000/detect
```

### FastAPI Implementation

```python
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI()
model = YOLO('yolov13n.pt')

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    # Read image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    
    # Run inference
    results = model(image, conf=0.25)
    
    # Extract detections
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for i in range(len(boxes)):
                detections.append({
                    'class_id': int(boxes.cls[i]),
                    'class_name': model.names[int(boxes.cls[i])],
                    'confidence': float(boxes.conf[i]),
                    'bbox': boxes.xyxy[i].tolist()
                })
    
    return {'detections': detections}

# Run with: uvicorn api:app --host 0.0.0.0 --port 8000
```

### Gradio Web Interface

```python
import gradio as gr
from ultralytics import YOLO
from PIL import Image

model = YOLO('yolov13n.pt')

def detect_elements(image, conf_threshold):
    results = model(image, conf=conf_threshold)
    annotated = results[0].plot()
    
    # Convert BGR to RGB
    annotated = annotated[:, :, ::-1]
    
    return Image.fromarray(annotated)

# Create interface
interface = gr.Interface(
    fn=detect_elements,
    inputs=[
        gr.Image(type="pil", label="Upload Image"),
        gr.Slider(0.1, 0.9, 0.25, label="Confidence Threshold")
    ],
    outputs=gr.Image(type="pil", label="Detected Elements"),
    title="YOLOv13 PicCollage Element Detection",
    description="Upload an image to detect design elements"
)

interface.launch()
```

### Streamlit Dashboard

```python
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

st.title("YOLOv13 Element Detection")

# Load model
@st.cache_resource
def load_model():
    return YOLO('yolov13n.pt')

model = load_model()

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])

# Confidence slider
conf = st.slider('Confidence Threshold', 0.1, 0.9, 0.25)

if uploaded_file is not None:
    # Load image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    # Run inference
    with st.spinner('Detecting elements...'):
        results = model(image, conf=conf)
        annotated = results[0].plot()
        annotated = annotated[:, :, ::-1]  # BGR to RGB
    
    # Display results
    st.image(annotated, caption='Detected Elements', use_column_width=True)
    
    # Show statistics
    boxes = results[0].boxes
    if boxes is not None:
        st.write(f"**Total Detections:** {len(boxes)}")
        
        # Class distribution
        class_counts = {}
        for cls_id in boxes.cls.cpu().numpy():
            class_name = model.names[int(cls_id)]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        st.write("**Class Distribution:**")
        for cls_name, count in class_counts.items():
            st.write(f"- {cls_name}: {count}")
```

---

## ❗ Troubleshooting

### Common Issues and Solutions

#### 1. CUDA Out of Memory

```python
# Reduce batch size or image size
results = model('image.jpg', imgsz=416)  # Smaller image size

# Use CPU instead
results = model('image.jpg', device='cpu')

# Use half precision (FP16)
results = model('image.jpg', half=True)
```

#### 2. Model Not Found

```bash
# Ensure model file exists
ls -lh yolov13n.pt

# Download model if needed
wget https://github.com/iMoonLab/yolov13/releases/download/v1.0/yolov13n.pt
```

#### 3. No Detections

```python
# Lower confidence threshold
results = model('image.jpg', conf=0.1)

# Check model classes
print(model.names)

# Verify image is loaded correctly
from PIL import Image
img = Image.open('image.jpg')
print(f"Image size: {img.size}, mode: {img.mode}")
```

#### 4. Slow Inference

```python
# Use smaller model
model = YOLO('yolov13n.pt')  # Fastest

# Use GPU
results = model('image.jpg', device='cuda:0')

# Reduce image size
results = model('image.jpg', imgsz=416)

# Disable verbose output
results = model('image.jpg', verbose=False)
```

#### 5. Import Errors

```bash
# Reinstall ultralytics
pip uninstall ultralytics
pip install ultralytics

# Check dependencies
pip install torch torchvision --upgrade
```

---

## 📚 Additional Resources

### Documentation
- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/)
- [YOLOv13 Paper](paper-yolov13.pdf)
- [Finetuning Guide](FINETUNING_PIPELINE.md)

### Scripts in This Repository
- `inference_hf_dataset.py` - Inference on HuggingFace dataset
- `visualize_dataset.py` - Visualize dataset with bounding boxes
- `preprocess_dataset.py` - Convert dataset to YOLO format
- `test_inference.py` - Test inference pipeline

### Model Files
- `yolov13n.pt` - Nano model (fastest)
- `yolov13s.pt` - Small model (balanced)
- `yolov13n.onnx` - ONNX export
- `yolov13n.engine` - TensorRT export

---

## 📝 Citation

If you use this model in your research, please cite:

```bibtex
@article{yolov13,
  title={YOLOv13: A Real-Time Object Detection System},
  author={iMoonLab},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2024}
}
```

---

## 📧 Support

For issues, questions, or contributions:
- GitHub Issues: https://github.com/iMoonLab/yolov13/issues
- Documentation: See `FINETUNING_PIPELINE.md` for training details

---

## ⚖️ License

This project is licensed under the terms specified in the [LICENSE](LICENSE) file.

---

**Happy Detecting! 🎯**
