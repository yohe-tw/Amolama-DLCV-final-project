"""
Example script for running SAM fine-tuning.
This can be used as a template or run directly after configuring the YAML file.
"""

import os
import sys
import shutil

# Add parent directory to path to import from sam_finetune_pipeline
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sam_finetune_pipeline.train import train
from sam_finetune_pipeline.model import load_sam
from sam_finetune_pipeline.utils import load_config, set_seed


def main():
    # Configuration file path
    config_path = 'config/sam_finetune_sam2.yaml'
    
    # Load configuration
    print(f"Loading configuration from {config_path}")
    args = load_config(config_path)
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Results will be saved to {args.save_dir}")
    
    # Copy config to save directory for reproducibility
    shutil.copy(config_path, os.path.join(args.save_dir, 'config.yaml'))
    
    # Set random seed for reproducibility
    set_seed(args.train.seed)
    print(f"Random seed set to {args.train.seed}")
    
    # Load SAM model
    print(f"Loading model: {args.model.name}")
    model = load_sam(args.model.name)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {total_params - trainable_params:,}")
    
    # Start training
    print("\n" + "="*50)
    print("Starting training...")
    print("="*50 + "\n")
    train(args, model)
    
    print("\n" + "="*50)
    print("Training completed successfully!")
    print(f"Check results in {args.save_dir}")
    print("="*50)


if __name__ == "__main__":
    main()
