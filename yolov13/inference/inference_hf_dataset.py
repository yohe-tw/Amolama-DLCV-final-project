"""
YOLO Inference on HuggingFace Dataset

This script performs inference on the PicCollage HuggingFace dataset directly,
processing images on-the-fly without requiring pre-conversion to YOLO format.
Results are saved in YOLO format (normalized coordinates) to a JSON file.

Example Usage:
    # Inference on first 100 samples with YOLOv13n model
    python inference_hf_dataset.py --model yolov13n.pt --num-samples 100 --output results.json
    
    # Inference on specific split with custom confidence threshold
    python inference_hf_dataset.py --model yolov13s.pt --split train --conf 0.3 --output predictions.json
    
    # Inference on all samples
    python inference_hf_dataset.py --model yolov13n.pt --num-samples -1 --output full_results.json
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset
import torch
from ultralytics import YOLO


class HFDatasetInference:
    """Run YOLO inference on HuggingFace dataset"""
    
    # Class names for the 5 element types
    CLASS_NAMES = ['SvgElement', 'TextElement', 'ImageElement', 'ColoredBackground', 'SvgMaskElement']
    
    def __init__(
        self,
        model_path: str,
        dataset_name: str = "WalkerHsu/DLCV2025_final_project_piccollage",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: Optional[str] = None
    ):
        """
        Initialize the inference engine
        
        Args:
            model_path: Path to YOLO model weights (.pt file)
            dataset_name: HuggingFace dataset identifier
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            device: Device to run inference on ('cpu', 'cuda', or None for auto)
        """
        self.model_path = model_path
        self.dataset_name = dataset_name
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Set device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        
        # Load YOLO model
        print(f"Loading model from {model_path}...")
        self.model = YOLO(model_path)
        self.model.to(self.device)
        print("✓ Model loaded successfully")
        
        # Statistics
        self.stats = {
            'total_images': 0,
            'total_detections': 0,
            'detections_per_image': [],
            'class_distribution': {name: 0 for name in self.CLASS_NAMES}
        }
    
    def load_dataset(self, split: str = 'train'):
        """
        Load HuggingFace dataset
        
        Args:
            split: Dataset split to load ('train', 'validation', 'test')
        """
        print(f"\nLoading dataset: {self.dataset_name} (split: {split})...")
        
        try:
            dataset = load_dataset(self.dataset_name)
            
            # Use train split if available
            if split in dataset:
                self.dataset = dataset[split]
            elif 'train' in dataset:
                self.dataset = dataset['train']
                print(f"  ⚠ Split '{split}' not found, using 'train' instead")
            else:
                raise ValueError(f"Dataset must contain '{split}' or 'train' split")
            
            print(f"✓ Dataset loaded successfully")
            print(f"  Total samples: {len(self.dataset)}")
            
            return self.dataset
            
        except Exception as e:
            print(f"✗ Error loading dataset: {e}")
            raise
    
    def preprocess_image(self, image) -> Image.Image:
        """
        Preprocess image for inference
        
        Args:
            image: Input image (PIL Image, numpy array, or tensor)
            
        Returns:
            PIL Image
        """
        # Convert to PIL Image if needed
        if not isinstance(image, Image.Image):
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            else:
                # Assume it's a tensor
                import torchvision.transforms as T
                transform = T.ToPILImage()
                image = transform(image)
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        return image
    
    def run_inference(self, image: Image.Image) -> List[Dict]:
        """
        Run YOLO inference on a single image
        
        Args:
            image: PIL Image
            
        Returns:
            List of detection dictionaries with YOLO format coordinates
        """
        # Get image dimensions
        img_width, img_height = image.size
        
        # Run inference
        results = self.model.predict(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )[0]
        
        # Extract detections
        detections = []
        
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
            confidences = results.boxes.conf.cpu().numpy()
            class_ids = results.boxes.cls.cpu().numpy().astype(int)
            
            for box, conf, cls_id in zip(boxes, confidences, class_ids):
                x1, y1, x2, y2 = box
                
                # Convert to YOLO format (normalized center coordinates)
                x_center = ((x1 + x2) / 2) / img_width
                y_center = ((y1 + y2) / 2) / img_height
                width = (x2 - x1) / img_width
                height = (y2 - y1) / img_height
                
                # Clip to valid range [0, 1]
                x_center = np.clip(x_center, 0.0, 1.0)
                y_center = np.clip(y_center, 0.0, 1.0)
                width = np.clip(width, 0.0, 1.0)
                height = np.clip(height, 0.0, 1.0)
                
                detection = {
                    'class_id': int(cls_id),
                    'class_name': self.CLASS_NAMES[cls_id] if cls_id < len(self.CLASS_NAMES) else f'class_{cls_id}',
                    'confidence': float(conf),
                    'bbox': {
                        'x_center': float(x_center),
                        'y_center': float(y_center),
                        'width': float(width),
                        'height': float(height)
                    },
                    'bbox_pixels': {
                        'x1': float(x1),
                        'y1': float(y1),
                        'x2': float(x2),
                        'y2': float(y2)
                    }
                }
                
                detections.append(detection)
                
                # Update statistics
                if cls_id < len(self.CLASS_NAMES):
                    self.stats['class_distribution'][self.CLASS_NAMES[cls_id]] += 1
        
        return detections
    
    def process_dataset(
        self,
        num_samples: int = -1,
        start_idx: int = 0,
        split: str = 'train'
    ) -> List[Dict]:
        """
        Process dataset and run inference on images
        
        Args:
            num_samples: Number of samples to process (-1 for all)
            start_idx: Starting index
            split: Dataset split to use
            
        Returns:
            List of results dictionaries
        """
        # Load dataset
        self.load_dataset(split)
        
        # Determine number of samples to process
        total_samples = len(self.dataset)
        if num_samples < 0:
            num_samples = total_samples - start_idx
        else:
            num_samples = min(num_samples, total_samples - start_idx)
        
        end_idx = start_idx + num_samples
        
        print(f"\nProcessing {num_samples} samples (indices {start_idx} to {end_idx-1})...")
        
        results = []
        
        for idx in tqdm(range(start_idx, end_idx), desc="Running inference"):
            try:
                # Get sample
                sample = self.dataset[idx]
                
                # Extract image
                image = sample['preview']
                
                # Preprocess image
                image = self.preprocess_image(image)
                
                # Run inference
                detections = self.run_inference(image)
                
                # Create result entry
                result = {
                    'sample_id': idx,
                    'image_width': image.width,
                    'image_height': image.height,
                    'num_detections': len(detections),
                    'detections': detections
                }
                
                results.append(result)
                
                # Update statistics
                self.stats['total_images'] += 1
                self.stats['total_detections'] += len(detections)
                self.stats['detections_per_image'].append(len(detections))
                
            except Exception as e:
                print(f"\n  ✗ Error processing sample {idx}: {e}")
                # Add empty result to maintain index alignment
                results.append({
                    'sample_id': idx,
                    'error': str(e),
                    'num_detections': 0,
                    'detections': []
                })
        
        return results
    
    def save_results(self, results: List[Dict], output_path: str):
        """
        Save inference results to JSON file
        
        Args:
            results: List of result dictionaries
            output_path: Output JSON file path
        """
        print(f"\nSaving results to {output_path}...")
        
        # Prepare output data
        output_data = {
            'metadata': {
                'model': self.model_path,
                'dataset': self.dataset_name,
                'conf_threshold': self.conf_threshold,
                'iou_threshold': self.iou_threshold,
                'device': self.device,
                'total_images': self.stats['total_images'],
                'total_detections': self.stats['total_detections'],
                'class_names': self.CLASS_NAMES
            },
            'results': results
        }
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"✓ Results saved successfully")
        print(f"  File size: {Path(output_path).stat().st_size / 1024:.2f} KB")
    
    def print_statistics(self):
        """Print inference statistics"""
        print("\n" + "="*60)
        print("INFERENCE STATISTICS")
        print("="*60)
        
        print(f"\nTotal Images Processed: {self.stats['total_images']}")
        print(f"Total Detections: {self.stats['total_detections']}")
        
        if self.stats['detections_per_image']:
            detections_per_img = np.array(self.stats['detections_per_image'])
            print(f"\nDetections per Image:")
            print(f"  Mean: {detections_per_img.mean():.2f}")
            print(f"  Median: {np.median(detections_per_img):.0f}")
            print(f"  Min: {detections_per_img.min():.0f}")
            print(f"  Max: {detections_per_img.max():.0f}")
        
        print(f"\nClass Distribution:")
        total_detections = sum(self.stats['class_distribution'].values())
        
        for class_name, count in self.stats['class_distribution'].items():
            percentage = (count / total_detections * 100) if total_detections > 0 else 0
            print(f"  {class_name:20s} {count:6d} ({percentage:5.2f}%)")
        
        print("\n" + "="*60)
    
    def run(
        self,
        output_path: str,
        num_samples: int = -1,
        start_idx: int = 0,
        split: str = 'train'
    ):
        """
        Run complete inference pipeline
        
        Args:
            output_path: Output JSON file path
            num_samples: Number of samples to process (-1 for all)
            start_idx: Starting index
            split: Dataset split to use
        """
        try:
            print("\n" + "="*60)
            print("YOLO INFERENCE ON HUGGINGFACE DATASET")
            print("="*60)
            
            # Process dataset
            results = self.process_dataset(num_samples, start_idx, split)
            
            # Save results
            self.save_results(results, output_path)
            
            # Print statistics
            self.print_statistics()
            
            print("\n" + "="*60)
            print("✓ INFERENCE COMPLETED SUCCESSFULLY!")
            print("="*60)
            print(f"\nResults saved to: {Path(output_path).absolute()}")
            
        except Exception as e:
            print(f"\n✗ Error during inference: {e}")
            raise


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run YOLO inference on HuggingFace PicCollage dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Inference on first 100 samples
    python inference_hf_dataset.py --model yolov13n.pt --num-samples 100 --output results.json
    
    # Inference on validation split with custom threshold
    python inference_hf_dataset.py --model yolov13s.pt --split validation --conf 0.3
    
    # Inference on all samples
    python inference_hf_dataset.py --model yolov13n.pt --num-samples -1 --output full_results.json
    
    # Process samples starting from index 500
    python inference_hf_dataset.py --model yolov13n.pt --start-idx 500 --num-samples 200
        """
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to YOLO model weights (.pt file)'
    )
    
    parser.add_argument(
        '--dataset-name',
        type=str,
        default="WalkerHsu/DLCV2025_final_project_piccollage",
        help='HuggingFace dataset name'
    )
    
    parser.add_argument(
        '--split',
        type=str,
        default='train',
        help='Dataset split to use (default: train)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='inference_results.json',
        help='Output JSON file path (default: inference_results.json)'
    )
    
    parser.add_argument(
        '--num-samples',
        type=int,
        default=100,
        help='Number of samples to process (-1 for all, default: 100)'
    )
    
    parser.add_argument(
        '--start-idx',
        type=int,
        default=0,
        help='Starting sample index (default: 0)'
    )
    
    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Confidence threshold (default: 0.25)'
    )
    
    parser.add_argument(
        '--iou',
        type=float,
        default=0.45,
        help='IoU threshold for NMS (default: 0.45)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to run inference on (cpu, cuda, or None for auto)'
    )
    
    args = parser.parse_args()
    
    # Create inference engine
    inference = HFDatasetInference(
        model_path=args.model,
        dataset_name=args.dataset_name,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device
    )
    
    # Run inference
    inference.run(
        output_path=args.output,
        num_samples=args.num_samples,
        start_idx=args.start_idx,
        split=args.split
    )


if __name__ == "__main__":
    main()
