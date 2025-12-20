# SAM Fine-tuning Pipeline

A complete pipeline for fine-tuning Segment Anything Model (SAM) on custom datasets with mask and bounding box annotations.

## Project Structure

```
sam_finetune_pipeline/
├── config/
│   └── sam_finetune.yaml          # Training configuration
├── dataset/
│   ├── __init__.py
│   └── dataset.py                 # Dataset loader
├── model/
│   ├── __init__.py
│   └── load_sam_model.py          # SAM model loading utilities
├── train/
│   ├── __init__.py
│   └── train.py                   # Main training script
├── utils/
│   ├── __init__.py
│   ├── saver.py                   # Model and log saver
│   └── utils.py                   # Utility functions
├── log/                           # Training logs (auto-created)
├── README.md
└── requirements.txt
```

## Features

- ✅ SAM/SAM2 model fine-tuning with frozen vision encoder
- ✅ Support for mask and bounding box annotations
- ✅ Multi-loss training (Focal + Dice + IoU)
- ✅ Mixed precision training (AMP)
- ✅ Gradient accumulation
- ✅ Learning rate scheduling (Cosine/Linear with warmup)
- ✅ EMA (Exponential Moving Average) model support
- ✅ Comprehensive logging and checkpointing
- ✅ Training curve visualization

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Format

Your dataset should be organized as follows:

```
dataset/
├── images/
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
├── masks/
│   ├── image_001_0.png    # First instance mask
│   ├── image_001_1.png    # Second instance mask
│   ├── image_002_0.png
│   └── ...
└── bboxes/ (optional)
    ├── image_001.json
    ├── image_002.json
    └── ...
```

**Bbox JSON format:**
```json
{
  "bboxes": [
    [x_min, y_min, x_max, y_max],
    [x_min, y_min, x_max, y_max]
  ]
}
```

## Configuration

Edit `config/sam_finetune.yaml` to set your training parameters:

```yaml
model:
  name: "facebook/sam-vit-base"  # or sam2.1-hiera-base-plus

dataset:
  image_dir: "/path/to/images"
  mask_dir: "/path/to/masks"
  bbox_dir: "/path/to/bboxes"  # optional
  max_samples: .inf

train:
  epochs: 50
  batch_size: 4
  lr: 1e-4
  device: "cuda"
  # ... more parameters
```

## Usage

### Basic Training

```python
from sam_finetune_pipeline.train import train
from sam_finetune_pipeline.model import load_sam
from sam_finetune_pipeline.utils import load_config, set_seed
import os, shutil

# Load configuration
config = 'sam_finetune_pipeline/config/sam_finetune.yaml'
args = load_config(config)

# Setup
os.makedirs(args.save_dir, exist_ok=True)
shutil.copy(config, os.path.join(args.save_dir, 'config.yaml'))
set_seed(args.train.seed)

# Load model
model = load_sam(args.model.name)

# Train
train(args, model)
```

### Running from Command Line

```bash
cd sam_finetune_pipeline/train
python train.py
```

## Training Features

### Loss Function

The pipeline uses a composite loss:
- **Focal Loss**: Handles class imbalance in mask prediction
- **Dice Loss**: Optimizes overlap between predicted and ground truth masks
- **IoU Loss**: Matches predicted IoU scores with actual IoU

### Optimizer Options

- AdamW (default)
- Adam
- SGD with momentum

### Learning Rate Scheduling

- Cosine annealing
- Linear decay
- Warmup support

### Advanced Features

- **Mixed Precision (AMP)**: Faster training with reduced memory
- **Gradient Accumulation**: Simulate larger batch sizes
- **EMA Model**: Stabilized model for better validation performance
- **Gradient Clipping**: Prevents exploding gradients

## Output

Training outputs are saved to the specified `save_dir`:

```
runs/sam_finetune/
├── config.yaml                        # Copy of training config
├── log.txt                            # Detailed training log
├── loss_accuracy_curve.png            # Training curves
└── checkpoints/
    ├── checkpoint_epoch_5.pth
    ├── checkpoint_epoch_10.pth
    ├── ...
    └── final_model.pth
```

## Model Loading

After training, load your fine-tuned model:

```python
from transformers import SamModel
import torch

model = SamModel.from_pretrained("facebook/sam-vit-base")
model.load_state_dict(torch.load('runs/sam_finetune/checkpoints/final_model.pth'))
```

## Customization

### Custom Loss Function

Modify `compute_sam_loss()` in `train/train.py` to implement custom loss functions.

### Custom Dataset

Extend `SamFineTuneDataset` in `dataset/dataset.py` to support different data formats.

### Validation

Implement validation logic in the `train()` function where indicated by TODO comments.

## Troubleshooting

**Out of Memory:**
- Reduce `batch_size`
- Increase `gradient_accumulation_steps`
- Enable `use_amp`

**Slow Training:**
- Increase `num_workers`
- Enable `use_amp`
- Use a smaller SAM variant

**Poor Convergence:**
- Adjust learning rate
- Increase warmup epochs
- Try different optimizers
- Tune loss weights

## Citation

If you use SAM in your research:

```bibtex
@article{kirillov2023segany,
  title={Segment Anything},
  author={Kirillov, Alexander and Mintun, Eric and Ravi, Nikhila and Mao, Hanzi and Rolland, Chloe and Gustafson, Laura and Xiao, Tete and Whitehead, Spencer and Berg, Alexander C. and Lo, Wan-Yen and Doll{\'a}r, Piotr and Girshick, Ross},
  journal={arXiv:2304.02643},
  year={2023}
}
```

## License

This pipeline follows the licenses of its dependencies (SAM, PyTorch, etc.).
