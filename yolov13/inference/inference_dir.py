"""
YOLO Inference on Directory of Images

This script performs inference on a directory of images,
processing images and saving bounding box predictions in JSON format.

Example Usage:
    python inference_dir.py --input_dir /path/to/images --output_dir /path/to/output --model yolov13n.pt
"""

import json
import os
import shutil
import glob
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from ultralytics import YOLO


class DirectoryInference:
    """Run YOLO inference on directory of images"""
    
    # Class names for the 5 element types
    CLASS_NAMES = ['SvgElement', 'TextElement', 'ImageElement', 'ColoredBackground', 'SvgMaskElement']
    
    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        class_agnogtic_iou_threshold: float = 1.0,  # turn off class-agnostic NMS by default
        device: Optional[str] = None
    ):
        """
        Initialize the inference engine
        
        Args:
            model_path: Path to YOLO model weights (.pt file)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            class_agnogtic_iou_threshold: IoU threshold for class-agnostic NMS
            device: Device to run inference on ('cpu', 'cuda', or None for auto)
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.class_agnogtic_iou_threshold = class_agnogtic_iou_threshold
        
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
    
    def get_image_files(self, image_dir: str) -> List[str]:
        """Get all image files from directory"""
        image_extensions = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(image_dir, f'*{ext}')))
        return sorted(image_files)
    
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
    
    def calculate_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """
        Calculate Intersection over Union (IoU) between two boxes
        
        Args:
            box1: [x1, y1, x2, y2]
            box2: [x1, y1, x2, y2]
        
        Returns:
            IoU value
        """
        # Calculate intersection area
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])
        
        if x2_inter <= x1_inter or y2_inter <= y1_inter:
            return 0.0
        
        inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        
        # Calculate union area
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area
        
        if union_area == 0:
            return 0.0
        
        return inter_area / union_area
    
    def apply_class_agnostic_nms(self, boxes: np.ndarray, confidences: np.ndarray, iou_threshold: float) -> np.ndarray:
        """
        Apply class-agnostic Non-Maximum Suppression
        
        Args:
            boxes: Array of boxes in format [x1, y1, x2, y2]
            confidences: Array of confidence scores
            iou_threshold: IoU threshold for suppression
        
        Returns:
            Indices of boxes to keep
        """
        if len(boxes) == 0:
            return np.array([], dtype=int)
        
        # Sort by confidence (descending)
        sorted_indices = np.argsort(confidences)[::-1]
        
        keep = []
        while len(sorted_indices) > 0:
            # Take the box with highest confidence
            current_idx = sorted_indices[0]
            keep.append(current_idx)
            
            if len(sorted_indices) == 1:
                break
            
            # Calculate IoU with remaining boxes
            current_box = boxes[current_idx]
            remaining_indices = sorted_indices[1:]
            remaining_boxes = boxes[remaining_indices]
            
            ious = np.array([self.calculate_iou(current_box, box) for box in remaining_boxes])
            
            # Keep boxes with IoU < threshold
            mask = ious < iou_threshold
            sorted_indices = remaining_indices[mask]
        
        return np.array(keep)
    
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
            
            # Apply class-agnostic NMS to filter overlapping boxes regardless of class
            if self.class_agnogtic_iou_threshold < 1.0: # if not 1.0, then apply class-agnostic NMS
                keep_indices = self.apply_class_agnostic_nms(boxes, confidences, self.class_agnogtic_iou_threshold)
                
                # Filter boxes, confidences, and class_ids using keep_indices
                boxes = boxes[keep_indices]
                confidences = confidences[keep_indices]
                class_ids = class_ids[keep_indices]
            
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
    
    def process_directory(self, input_dir: str, output_dir: str):
        """
        Process directory of images and run inference
        
        Args:
            input_dir: Directory containing input images
            output_dir: Directory to save bbox predictions
        """
        # Get all image files
        image_files = self.get_image_files(input_dir)
        
        if len(image_files) == 0:
            print(f"⚠ No image files found in {input_dir}")
            return
        
        print(f"\nProcessing {len(image_files)} images from {input_dir}...")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Process each image
        for image_path in tqdm(image_files, desc="Running inference"):
            try:
                # Get image basename
                image_basename = os.path.splitext(os.path.basename(image_path))[0]
                
                # Load and preprocess image
                image = Image.open(image_path)
                image = self.preprocess_image(image)
                
                # Run inference
                detections = self.run_inference(image)
                
                # Save results to JSON file (one per image)
                output_path = os.path.join(output_dir, f"{image_basename}.json")
                result = {
                    'image_path': image_path,
                    'image_width': image.width,
                    'image_height': image.height,
                    'num_detections': len(detections),
                    'bboxes': detections
                }
                
                with open(output_path, 'w') as f:
                    json.dump(result, f, indent=2)
                
                # Update statistics
                self.stats['total_images'] += 1
                self.stats['total_detections'] += len(detections)
                self.stats['detections_per_image'].append(len(detections))
                
            except Exception as e:
                print(f"\n  ✗ Error processing {image_path}: {e}")
                continue
        
        print(f"\n✓ Processed {self.stats['total_images']} images")
        print(f"  Total detections: {self.stats['total_detections']}")
        print(f"  Results saved to: {output_dir}")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run YOLO inference on directory of images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Inference on directory of images
    python inference_dir.py --input_dir /path/to/images --output_dir /path/to/output --model yolov13n.pt
    
    # With custom thresholds
    python inference_dir.py --input_dir /path/to/images --output_dir /path/to/output --model yolov13s.pt --conf 0.3 --iou 0.5
        """
    )
    
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Directory containing input images'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save bbox predictions (JSON files)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to YOLO model weights (.pt file)'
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
    
    parser.add_argument(
        '--class-agnogtic-iou-threshold',
        dest='class_agnogtic_iou_threshold',
        type=float,
        default=1.0,
        help='IoU threshold for class-agnostic NMS (default: 1.0). If 1.0, then class-agnostic NMS is disabled.'
    )
    
    args = parser.parse_args()

    # clear the output directory
    if os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create inference engine
    inference = DirectoryInference(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
        class_agnogtic_iou_threshold=args.class_agnogtic_iou_threshold
    )
    
    # Process directory
    inference.process_directory(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()

