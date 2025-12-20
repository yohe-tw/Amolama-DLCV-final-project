# YOLOv13 Finetuning Pipeline for PicCollage Dataset

## 📋 Table of Contents
1. [Big Picture Overview](#big-picture-overview)
2. [Dataset Analysis](#dataset-analysis)
3. [Data Preparation](#data-preparation)
4. [Model Configuration](#model-configuration)
5. [Training Pipeline](#training-pipeline)
6. [Evaluation & Validation](#evaluation--validation)
7. [Export & Deployment](#export--deployment)
8. [Best Practices & Tips](#best-practices--tips)

---

## 🎯 Big Picture Overview

### Pipeline Architecture
```
┌─────────────────────────────────────────────────────────────────┐
│                    YOLO FINETUNING PIPELINE                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  PHASE 1: Data Preparation                                      │
│  ├── Load HuggingFace Dataset                                   │
│  ├── Analyze Data Structure                                     │
│  ├── Extract Element Bounding Boxes                             │
│  └── Convert to YOLO Format (images + labels)                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  PHASE 2: Dataset Organization                                  │
│  ├── Create Directory Structure                                 │
│  ├── Split Train/Val/Test Sets                                  │
│  ├── Generate data.yaml Configuration                           │
│  └── Verify Data Integrity                                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  PHASE 3: Model Configuration                                   │
│  ├── Select Base Model (yolov13n/s/m/l/x)                      │
│  ├── Configure Hyperparameters                                  │
│  ├── Set Training Parameters                                    │
│  └── Define Augmentation Strategy                               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  PHASE 4: Training                                              │
│  ├── Initialize Pretrained Weights                              │
│  ├── Run Training Loop                                          │
│  ├── Monitor Metrics (mAP, Loss)                                │
│  └── Save Checkpoints                                           │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  PHASE 5: Evaluation & Validation                               │
│  ├── Run Validation                                             │
│  ├── Analyze Predictions                                        │
│  ├── Generate Confusion Matrix                                  │
│  └── Fine-tune Hyperparameters                                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  PHASE 6: Export & Deployment                                   │
│  ├── Export to ONNX/TensorRT/Engine                             │
│  ├── Optimize for Inference                                     │
│  ├── Test Inference Speed                                       │
│  └── Deploy Model                                               │
└─────────────────────────────────────────────────────────────────┘
```

### Key Objectives
- **Input**: PicCollage HuggingFace dataset with design elements
- **Task**: Detect and classify design elements (SvgElement, TextElement, ImageElement, ColoredBackground, SvgMaskElement)
- **Output**: Fine-tuned YOLOv13 model optimized for design element detection

---

## 📊 Dataset Analysis

### Current Dataset Structure
Based on `dataset_info.txt`, the PicCollage dataset contains:

```python
Dataset Features:
├── Canvas Information
│   ├── id: unique identifier
│   ├── canvas_width: 1024 (standard)
│   ├── canvas_height: 1024 (standard)
│   ├── format: Instagram Story, Facebook, etc.
│   └── category: various design categories
│
├── Design Elements (List of Elements)
│   ├── type: [SvgElement, TextElement, ImageElement, ColoredBackground, SvgMaskElement]
│   ├── Bounding Box Coordinates
│   │   ├── left: x-coordinate (float32, normalized 0-1)
│   │   ├── top: y-coordinate (float32, normalized 0-1)
│   │   ├── width: element width (float32, normalized 0-1)
│   │   └── height: element height (float32, normalized 0-1)
│   │
│   ├── Visual Properties
│   │   ├── angle: rotation angle
│   │   ├── opacity: transparency level
│   │   └── color: element colors
│   │
│   └── Element-Specific Attributes
│       ├── For TextElement: text, font, font_size, font_bold, font_italic
│       ├── For ImageElement: image data
│       └── For SvgElement: svg mask data
│
└── Preview: RGB image (3, 1024, 1024) tensor
```

### Key Insights
1. **Multi-element Detection**: Each canvas contains multiple design elements
2. **5 Object Classes**: SvgElement, TextElement, ImageElement, ColoredBackground, SvgMaskElement
3. **Normalized Coordinates**: Bounding boxes are in normalized format (0-1)
4. **Fixed Canvas Size**: All canvases are 1024x1024 pixels
5. **Complex Layouts**: Elements can overlap and have various transformations

---

## 🔧 Data Preparation

### Step 1: Parse Dataset and Extract Annotations

The dataset uses a different format than standard YOLO, so conversion is needed:

```python
# Pseudo-code structure
def convert_piccollage_to_yolo():
    """
    Convert PicCollage HuggingFace dataset to YOLO format
    
    YOLO Format Requirements:
    - One .txt file per image
    - Each line: <class_id> <x_center> <y_center> <width> <height>
    - All values normalized to [0, 1]
    """
    
    # Class mapping
    class_mapping = {
        'SvgElement': 0,
        'TextElement': 1,
        'ImageElement': 2,
        'ColoredBackground': 3,
        'SvgMaskElement': 4
    }
    
    for sample in dataset['train']:
        # Extract image
        image = sample['preview']  # PIL Image or tensor
        
        # Extract elements
        elements = {
            'type': sample['type'],          # List of element types
            'left': sample['left'],          # List of x coordinates
            'top': sample['top'],            # List of y coordinates
            'width': sample['width'],        # List of widths
            'height': sample['height']       # List of heights
        }
        
        # Convert to YOLO format
        yolo_annotations = []
        for i in range(len(elements['type'])):
            class_id = class_mapping[elements['type'][i]]
            
            # PicCollage uses top-left corner, YOLO uses center
            x_left = elements['left'][i]
            y_top = elements['top'][i]
            w = elements['width'][i]
            h = elements['height'][i]
            
            # Convert to center coordinates
            x_center = x_left + w / 2
            y_center = y_top + h / 2
            
            # YOLO format: class_id x_center y_center width height
            yolo_annotations.append(f"{class_id} {x_center} {y_center} {w} {h}")
        
        # Save image and annotation
        save_image_and_label(image, yolo_annotations, sample_id)
```

### Step 2: Create YOLO Dataset Structure

```
datasets/
└── piccollage_yolo/
    ├── images/
    │   ├── train/
    │   │   ├── image_0000001.jpg
    │   │   ├── image_0000002.jpg
    │   │   └── ...
    │   ├── val/
    │   │   ├── image_0100001.jpg
    │   │   └── ...
    │   └── test/
    │       ├── image_0200001.jpg
    │       └── ...
    │
    └── labels/
        ├── train/
        │   ├── image_0000001.txt
        │   ├── image_0000002.txt
        │   └── ...
        ├── val/
        │   ├── image_0100001.txt
        │   └── ...
        └── test/
            ├── image_0200001.txt
            └── ...
```

### Step 3: Create Dataset Configuration File

Create `piccollage.yaml`:

```yaml
# PicCollage Dataset Configuration for YOLOv13
path: /path/to/datasets/piccollage_yolo  # dataset root dir
train: images/train  # train images (relative to 'path')
val: images/val      # val images (relative to 'path')
test: images/test    # test images (optional)

# Classes
nc: 5  # number of classes
names:
  0: SvgElement
  1: TextElement
  2: ImageElement
  3: ColoredBackground
  4: SvgMaskElement

# Additional info (optional)
download: |
  # Download script or HuggingFace dataset info
  from datasets import load_dataset
  dataset = load_dataset("WalkerHsu/DLCV2025_final_project_piccollage")
```

### Step 4: Data Quality Checks

```python
# Pseudo-code for validation
def validate_dataset():
    """
    Verify dataset integrity:
    - Check image-label pairs match
    - Verify bounding box coordinates are in [0, 1]
    - Ensure all class IDs are valid
    - Check for empty annotations
    - Validate image dimensions
    """
    
    checks = {
        'total_images': 0,
        'total_labels': 0,
        'mismatched_pairs': [],
        'invalid_bboxes': [],
        'empty_annotations': [],
        'class_distribution': {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    }
    
    # Run validation checks...
    return checks
```

---

## ⚙️ Model Configuration

### Step 1: Select Base Model

Choose based on your requirements:

| Model      | Size | Speed | Accuracy | Use Case                    |
|------------|------|-------|----------|-----------------------------|
| yolov13n   | 3MB  | Fast  | Good     | Real-time, mobile           |
| yolov13s   | 7MB  | Fast  | Better   | Balanced performance        |
| yolov13m   | 15MB | Medium| Better   | Good accuracy needed        |
| yolov13l   | 25MB | Slow  | Best     | High accuracy required      |
| yolov13x   | 40MB | Slower| Best     | Maximum accuracy, research  |

**Recommendation**: Start with `yolov13s` or `yolov13m` for design element detection.

### Step 2: Configure Training Parameters

Create `train_config.yaml` or use command-line arguments:

```yaml
# Training Configuration
model: yolov13s.pt        # pretrained model
data: piccollage.yaml     # dataset config
epochs: 100               # training epochs (can increase to 200-300)
batch: 16                 # batch size (adjust based on GPU memory)
imgsz: 1024              # input image size (matches your dataset)

# Optimizer settings
optimizer: AdamW          # AdamW often works well for finetuning
lr0: 0.001               # initial learning rate (lower for finetuning)
lrf: 0.01                # final learning rate (as fraction of lr0)
momentum: 0.937          # SGD momentum/Adam beta1
weight_decay: 0.0005     # optimizer weight decay

# Augmentation settings (adjust for design elements)
hsv_h: 0.015             # image HSV-Hue augmentation (fraction)
hsv_s: 0.7               # image HSV-Saturation augmentation (fraction)
hsv_v: 0.4               # image HSV-Value augmentation (fraction)
degrees: 0.0             # rotation augmentation (±degrees)
translate: 0.1           # translation augmentation (fraction)
scale: 0.5               # scale augmentation (gain)
shear: 0.0               # shear augmentation (±degrees)
perspective: 0.0         # perspective augmentation (probability)
flipud: 0.0              # vertical flip probability
fliplr: 0.5              # horizontal flip probability
mosaic: 1.0              # mosaic augmentation probability
mixup: 0.0               # mixup augmentation probability

# Training settings
patience: 50             # early stopping patience
save_period: 10          # save checkpoint every N epochs
device: 0                # GPU device (0,1,2,3 or cpu)
workers: 8               # dataloader workers
project: runs/train      # save results to project/name
name: piccollage_yolov13 # experiment name
exist_ok: False          # overwrite existing experiment
pretrained: True         # use pretrained weights
verbose: True            # verbose output
amp: True                # automatic mixed precision
freeze: 10               # freeze first N layers (backbone)

# Validation settings
val: True                # validate during training
save_json: False         # save results to JSON
plots: True              # save plots during training
```

### Step 3: Hyperparameter Tuning Suggestions

```python
# Hyperparameter ranges for experimentation
hyperparameter_space = {
    'learning_rate': [0.0001, 0.001, 0.01],
    'batch_size': [8, 16, 32],  # based on GPU memory
    'image_size': [640, 1024],  # 1024 matches your dataset
    'augmentation_strength': ['low', 'medium', 'high'],
    'freeze_layers': [0, 10, 20],  # layers to freeze
    'warmup_epochs': [3, 5, 10],
}

# Recommended starting point
default_config = {
    'lr0': 0.001,
    'batch': 16,
    'imgsz': 1024,
    'freeze': 10,
    'warmup_epochs': 5,
    'augmentation': 'medium'
}
```

---

## 🚂 Training Pipeline

### Step 1: Initialize Training

```python
from ultralytics import YOLO

# Load pretrained model
model = YOLO('yolov13s.pt')

# Start training
results = model.train(
    data='piccollage.yaml',
    epochs=100,
    imgsz=1024,
    batch=16,
    name='piccollage_yolov13s',
    # ... other parameters
)
```

### Step 2: Training Workflow

```
Training Loop:
├── Epoch 1-10: Warmup Phase
│   ├── Gradually increase learning rate
│   └── Learn basic patterns
│
├── Epoch 11-50: Main Training
│   ├── Full learning rate
│   ├── Strong augmentation
│   └── Regular checkpoints
│
├── Epoch 51-90: Fine-tuning
│   ├── Decreasing learning rate
│   ├── Reduced augmentation (mosaic disabled at close_mosaic=10)
│   └── Model refinement
│
└── Epoch 91-100: Final Optimization
    ├── Minimal learning rate
    ├── No mosaic augmentation
    └── Best model selection
```

### Step 3: Monitor Training

Key metrics to track:

```python
training_metrics = {
    'Loss Metrics': {
        'box_loss': 'Bounding box regression loss',
        'cls_loss': 'Classification loss',
        'dfl_loss': 'Distribution focal loss'
    },
    
    'Validation Metrics': {
        'mAP50': 'Mean Average Precision at IoU=0.5',
        'mAP50-95': 'Mean Average Precision at IoU=0.5:0.95',
        'precision': 'Precision score',
        'recall': 'Recall score'
    },
    
    'Per-Class Metrics': {
        'mAP_per_class': 'mAP for each element type',
        'precision_per_class': 'Precision per class',
        'recall_per_class': 'Recall per class'
    }
}
```

### Step 4: Checkpointing Strategy

```
runs/train/piccollage_yolov13s/
├── weights/
│   ├── best.pt          # Best model based on mAP
│   ├── last.pt          # Last epoch checkpoint
│   └── epoch_*.pt       # Periodic checkpoints
│
├── train_batch*.jpg     # Training batch visualizations
├── val_batch*.jpg       # Validation batch visualizations
├── results.png          # Training curves
├── confusion_matrix.png # Confusion matrix
├── PR_curve.png         # Precision-Recall curve
├── F1_curve.png         # F1 score curve
└── labels.jpg           # Label distribution
```

### Step 5: Resume Training (if interrupted)

```python
# Resume from last checkpoint
model = YOLO('runs/train/piccollage_yolov13s/weights/last.pt')
results = model.train(
    resume=True  # Resume from last checkpoint
)
```

---

## 📈 Evaluation & Validation

### Step 1: Run Validation

```python
# Load best model
model = YOLO('runs/train/piccollage_yolov13s/weights/best.pt')

# Validate on test set
metrics = model.val(
    data='piccollage.yaml',
    split='test',
    save_json=True,
    save_hybrid=True,
    conf=0.25,
    iou=0.7,
    max_det=300
)

# Print metrics
print(f"mAP50: {metrics.box.map50}")
print(f"mAP50-95: {metrics.box.map}")
print(f"Precision: {metrics.box.mp}")
print(f"Recall: {metrics.box.mr}")
```

### Step 2: Analyze Per-Class Performance

```python
# Per-class analysis
class_names = ['SvgElement', 'TextElement', 'ImageElement', 
               'ColoredBackground', 'SvgMaskElement']

for i, class_name in enumerate(class_names):
    print(f"\n{class_name} Performance:")
    print(f"  mAP50: {metrics.box.maps[i]}")
    print(f"  Precision: {metrics.box.p[i]}")
    print(f"  Recall: {metrics.box.r[i]}")
```

### Step 3: Visualize Predictions

```python
# Run inference on test images
results = model.predict(
    source='datasets/piccollage_yolo/images/test',
    save=True,
    save_txt=True,
    save_conf=True,
    conf=0.25,
    iou=0.7,
    show_labels=True,
    show_conf=True
)

# Analyze results
for result in results:
    # Access bounding boxes
    boxes = result.boxes.xyxy  # Box coordinates
    confs = result.boxes.conf  # Confidence scores
    classes = result.boxes.cls # Class labels
    
    # Visualize or save
    result.save(filename='prediction.jpg')
```

### Step 4: Error Analysis

```python
def analyze_errors(model, test_dataset):
    """
    Identify common failure modes:
    - False positives: Detected but not present
    - False negatives: Present but not detected
    - Misclassifications: Wrong class
    - Localization errors: Wrong bounding box
    - Overlapping elements: Confusion between classes
    """
    
    error_categories = {
        'false_positives': [],
        'false_negatives': [],
        'misclassifications': [],
        'localization_errors': [],
        'overlapping_confusion': []
    }
    
    # Analyze each prediction vs ground truth
    # Categorize errors for targeted improvement
    
    return error_categories
```

### Step 5: Iterative Improvement

```
Improvement Cycle:
│
├── Analyze Errors
│   └── Identify weak classes or scenarios
│
├── Adjust Strategy
│   ├── Increase epochs
│   ├── Modify augmentation
│   ├── Adjust confidence thresholds
│   ├── Add hard examples
│   └── Fine-tune hyperparameters
│
├── Retrain
│   └── Use insights from error analysis
│
└── Re-evaluate
    └── Compare metrics, repeat if needed
```

---

## 🚀 Export & Deployment

### Step 1: Export Model

```python
# Load trained model
model = YOLO('runs/train/piccollage_yolov13s/weights/best.pt')

# Export to different formats
# ONNX (cross-platform)
model.export(format='onnx', dynamic=True)

# TensorRT (NVIDIA GPUs, fastest)
model.export(format='engine', half=True, device=0)

# CoreML (Apple devices)
model.export(format='coreml')

# TFLite (mobile/edge devices)
model.export(format='tflite')

# OpenVINO (Intel hardware)
model.export(format='openvino')
```

### Step 2: Optimize for Inference

```python
# Export with optimizations
model.export(
    format='engine',           # TensorRT for NVIDIA
    half=True,                # FP16 precision (2x faster)
    dynamic=False,            # Fixed input size
    simplify=True,            # Simplify ONNX
    workspace=4,              # TensorRT workspace (GB)
    int8=False,               # INT8 quantization (optional)
)
```

### Step 3: Benchmark Performance

```python
# Benchmark exported model
from ultralytics import YOLO

model_onnx = YOLO('best.onnx')
model_engine = YOLO('best.engine')

# Run benchmarks
results_onnx = model_onnx.benchmark(
    data='piccollage.yaml',
    imgsz=1024,
    half=True,
    device=0
)

results_engine = model_engine.benchmark(
    data='piccollage.yaml',
    imgsz=1024,
    half=True,
    device=0
)

# Compare speeds
print(f"ONNX Speed: {results_onnx['speed']}")
print(f"TensorRT Speed: {results_engine['speed']}")
```

### Step 4: Production Inference

```python
# Load optimized model
model = YOLO('best.engine')  # or best.onnx

# Batch inference
results = model.predict(
    source='path/to/images/',
    stream=True,              # Memory-efficient streaming
    batch=16,                 # Batch processing
    conf=0.25,               # Confidence threshold
    iou=0.7,                 # NMS IoU threshold
    half=True,               # FP16 inference
    device=0,                # GPU device
    verbose=False            # Suppress output
)

# Process results
for result in results:
    # Extract detections
    boxes = result.boxes
    
    # Post-process as needed
    for box in boxes:
        class_id = int(box.cls)
        confidence = float(box.conf)
        bbox = box.xyxy[0].tolist()
        
        # Your application logic here
```

---

## 💡 Best Practices & Tips

### Data Preparation
1. **Balance Your Dataset**: Ensure all 5 element types are well-represented
2. **Data Augmentation**: Use augmentations that preserve element relationships
3. **Quality Over Quantity**: Clean, accurate annotations are crucial
4. **Validation Split**: Use 80/10/10 or 80/20 train/val/test split
5. **Handle Edge Cases**: Small elements, overlapping elements, rotated elements

### Training Optimization
1. **Start with Pretrained Weights**: Always use pretrained COCO weights
2. **Freeze Backbone Initially**: Freeze first 10 layers to preserve learned features
3. **Learning Rate Scheduling**: Use cosine LR scheduler with warmup
4. **Batch Size**: Largest batch size that fits in GPU memory (use `batch=-1` for auto)
5. **Image Size**: Use 1024 to match your dataset resolution
6. **Early Stopping**: Use patience=50 to prevent overfitting
7. **Gradient Accumulation**: If GPU memory limited, use smaller batch + accumulation

### Model Selection
1. **yolov13n**: For real-time applications, edge devices
2. **yolov13s**: Best balance of speed/accuracy for most use cases
3. **yolov13m**: When accuracy is more important than speed
4. **yolov13l/x**: Research, highest accuracy requirements

### Hyperparameter Tuning
1. **Learning Rate**: 0.001 for finetuning, 0.01 for training from scratch
2. **Augmentation**: Moderate augmentation for design elements (avoid excessive rotation)
3. **Confidence Threshold**: Start with 0.25, adjust based on precision/recall needs
4. **IoU Threshold**: 0.5-0.7 for NMS, depending on element overlap in your data

### Common Pitfalls to Avoid
1. ❌ **Overfitting**: Monitor train vs val loss gap
2. ❌ **Imbalanced Classes**: Use weighted loss or oversample rare classes
3. ❌ **Wrong Coordinate Format**: Ensure proper conversion from PicCollage to YOLO
4. ❌ **Ignoring Small Objects**: Consider multi-scale training
5. ❌ **Insufficient Training**: Design elements may need more epochs than natural images
6. ❌ **Not Validating Conversions**: Always visualize converted annotations before training

### Performance Optimization
1. **Mixed Precision (AMP)**: Enable for 2x speedup on modern GPUs
2. **TensorRT Export**: 3-5x faster inference than PyTorch
3. **Batch Inference**: Process multiple images together
4. **Input Resolution**: Lower resolution = faster but less accurate
5. **Model Distillation**: Train smaller model with larger model as teacher

### Debugging Tips
1. **Visualize Training Batches**: Check if augmentation is appropriate
2. **Monitor Learning Rate**: Ensure LR schedule is working
3. **Check Loss Components**: Identify which loss is problematic
4. **Validate Annotations**: Spot-check converted YOLO labels
5. **Test on Known Images**: Use simple test cases to verify model works

### Experiment Tracking
1. **Use Descriptive Names**: `piccollage_yolov13s_1024_aug_medium`
2. **Log Everything**: Hyperparameters, metrics, code version
3. **Save Checkpoints**: Don't just save best, save periodic checkpoints
4. **Document Changes**: Note what changed between experiments
5. **Version Control**: Git commit before each experiment

---

## 📚 Additional Resources

### Ultralytics Documentation
- [Training Guide](https://docs.ultralytics.com/modes/train/)
- [Prediction Guide](https://docs.ultralytics.com/modes/predict/)
- [Export Guide](https://docs.ultralytics.com/modes/export/)
- [Custom Dataset](https://docs.ultralytics.com/datasets/detect/)

### Useful Commands Reference

```bash
# Training
yolo detect train data=piccollage.yaml model=yolov13s.pt epochs=100 imgsz=1024

# Validation
yolo detect val model=runs/train/exp/weights/best.pt data=piccollage.yaml

# Prediction
yolo detect predict model=runs/train/exp/weights/best.pt source=test_images/

# Export
yolo export model=runs/train/exp/weights/best.pt format=onnx

# Benchmark
yolo benchmark model=runs/train/exp/weights/best.pt data=piccollage.yaml
```

### Python API Quick Reference

```python
from ultralytics import YOLO

# Load model
model = YOLO('yolov13s.pt')

# Train
model.train(data='piccollage.yaml', epochs=100)

# Validate
metrics = model.val()

# Predict
results = model('image.jpg')

# Export
model.export(format='onnx')
```

---

## 🎓 Summary

### Key Takeaways
1. **Data Quality is Critical**: Accurate annotations and proper format conversion
2. **Start Simple**: Begin with baseline model, iterate to improve
3. **Monitor Everything**: Track metrics, visualize predictions, analyze errors
4. **Experiment Systematically**: Change one variable at a time
5. **Optimize for Deployment**: Export to appropriate format for your platform

### Expected Timeline
- **Data Preparation**: 1-2 days
- **Initial Training**: 2-4 hours (100 epochs on modern GPU)
- **Evaluation & Tuning**: 1-2 days
- **Export & Testing**: 1 day
- **Total**: ~1 week for complete pipeline

### Success Metrics
- **mAP50 > 0.80**: Good detection performance
- **mAP50-95 > 0.60**: Strong across IoU thresholds
- **Per-class mAP > 0.70**: All element types detected well
- **Inference Speed**: <20ms per image on GPU (depends on model size)

Good luck with your YOLOv13 finetuning! 🚀
