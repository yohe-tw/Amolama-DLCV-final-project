"""
PicCollage to YOLO Format Preprocessing Script

This script converts the PicCollage HuggingFace dataset to YOLO detection format.
It handles:
- Loading the HuggingFace dataset
- Converting bounding box coordinates (top-left corner to center format)
- Creating proper directory structure
- Generating YOLO-format annotation files
- Creating dataset configuration YAML
- Data validation and quality checks
"""

import os
import yaml
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import Counter
import numpy as np
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset
import torchvision.transforms as T


class PicCollageToYOLO:
    """Convert PicCollage dataset to YOLO format"""
    
    # Class names for the 5 element types
    # The dataset uses integer class IDs (0-4), so we just map them directly
    CLASS_NAMES = ['SvgElement', 'TextElement', 'ImageElement', 'ColoredBackground', 'SvgMaskElement']
    
    # Number of classes
    NUM_CLASSES = 5
    
    def __init__(
        self,
        dataset_name: str = "WalkerHsu/DLCV2025_final_project_piccollage",
        output_dir: str = "./datasets/piccollage_yolo",
        train_split: float = 0.8,
        val_split: float = 0.1,
        test_split: float = 0.1,
        seed: int = 42
    ):
        """
        Initialize the converter
        
        Args:
            dataset_name: HuggingFace dataset identifier
            output_dir: Output directory for YOLO dataset
            train_split: Training set ratio
            val_split: Validation set ratio
            test_split: Test set ratio
            seed: Random seed for reproducibility
        """
        self.dataset_name = dataset_name
        self.output_dir = Path(output_dir)
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.seed = seed
        
        # Validate splits
        assert abs(train_split + val_split + test_split - 1.0) < 1e-6, \
            "Train/Val/Test splits must sum to 1.0"
        
        # Statistics
        self.stats = {
            'total_images': 0,
            'total_elements': 0,
            'class_distribution': Counter(),
            'elements_per_image': [],
            'invalid_bboxes': 0,
            'empty_annotations': 0
        }
        
    def create_directory_structure(self):
        """Create YOLO dataset directory structure"""
        print("Creating directory structure...")
        
        # Create main directories
        for split in ['train', 'val', 'test']:
            (self.output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
        
        print(f"✓ Directory structure created at {self.output_dir}")
    
    def load_dataset(self):
        """Load PicCollage dataset from HuggingFace"""
        print(f"Loading dataset: {self.dataset_name}...")
        
        try:
            dataset = load_dataset(self.dataset_name)
            print(f"✓ Dataset loaded successfully")
            print(f"  Available splits: {list(dataset.keys())}")
            
            # Use train split
            if 'train' in dataset:
                self.dataset = dataset['train']
                print(f"  Total samples: {len(self.dataset)}")
            else:
                raise ValueError("Dataset must contain 'train' split")
                
            return self.dataset
            
        except Exception as e:
            print(f"✗ Error loading dataset: {e}")
            raise
    
    def convert_bbox_to_yolo(
        self,
        left: float,
        top: float,
        width: float,
        height: float
    ) -> Tuple[float, float, float, float]:
        """
        Convert bounding box from top-left corner format to YOLO center format
        
        PicCollage format: (left, top, width, height) - top-left corner
        YOLO format: (x_center, y_center, width, height) - center point
        
        All coordinates are normalized to [0, 1]
        
        Args:
            left: X coordinate of top-left corner (0-1)
            top: Y coordinate of top-left corner (0-1)
            width: Box width (0-1)
            height: Box height (0-1)
            
        Returns:
            Tuple of (x_center, y_center, width, height) in YOLO format
        """
        x_center = left + width / 2.0
        y_center = top + height / 2.0
        
        return x_center, y_center, width, height
    
    def validate_bbox(
        self,
        x_center: float,
        y_center: float,
        width: float,
        height: float,
        tolerance: float = 0.01
    ) -> bool:
        """
        Validate bounding box coordinates
        
        Args:
            x_center: Center X coordinate (0-1)
            y_center: Center Y coordinate (0-1)
            width: Box width (0-1)
            height: Box height (0-1)
            tolerance: Tolerance for values slightly outside [0, 1]
            
        Returns:
            True if valid, False otherwise
        """
        # Check if values are in valid range (with small tolerance)
        if not (-tolerance <= x_center <= 1.0 + tolerance):
            return False
        if not (-tolerance <= y_center <= 1.0 + tolerance):
            return False
        if not (-tolerance <= width <= 1.0 + tolerance):
            return False
        if not (-tolerance <= height <= 1.0 + tolerance):
            return False
        
        # Check if box dimensions are positive
        if width <= 0 or height <= 0:
            return False
        
        # Clip values to [0, 1]
        x_center = np.clip(x_center, 0.0, 1.0)
        y_center = np.clip(y_center, 0.0, 1.0)
        width = np.clip(width, 0.0, 1.0)
        height = np.clip(height, 0.0, 1.0)
        
        return True
    
    def rotate_bbox_to_axis_aligned(
        self,
        left: float,
        top: float,
        width: float,
        height: float,
        angle: float
    ) -> Tuple[float, float, float, float]:
        """
        Convert rotated bounding box to axis-aligned bounding box
        
        Args:
            left: X coordinate of top-left corner
            top: Y coordinate of top-left corner
            width: Box width
            height: Box height
            angle: Rotation angle in degrees
            
        Returns:
            Tuple of (left, top, width, height) for axis-aligned box
        """
        # If angle is 0 or very small, return original box
        if abs(angle) < 1e-3:
            return left, top, width, height
        
        # Get center of the box
        center_x = left + width / 2.0
        center_y = top + height / 2.0
        
        # Define 4 corners relative to center
        corners = np.array([
            [-width/2, -height/2],  # top-left
            [width/2, -height/2],   # top-right
            [width/2, height/2],    # bottom-right
            [-width/2, height/2]    # bottom-left
        ])
        
        # Rotation matrix
        theta = np.radians(angle)
        rotation_matrix = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])
        
        # Rotate all corners
        rotated_corners = np.dot(corners, rotation_matrix.T)
        
        # Translate back to original center
        rotated_corners[:, 0] += center_x
        rotated_corners[:, 1] += center_y
        
        # Find axis-aligned bounding box
        new_left = rotated_corners[:, 0].min()
        new_top = rotated_corners[:, 1].min()
        new_right = rotated_corners[:, 0].max()
        new_bottom = rotated_corners[:, 1].max()
        
        new_width = new_right - new_left
        new_height = new_bottom - new_top
        
        return new_left, new_top, new_width, new_height
    
    def process_sample(
        self,
        sample: Dict,
        split: str,
        image_id: int
    ) -> Tuple[bool, int]:
        """
        Process a single sample and save image + annotation
        
        Args:
            sample: Dataset sample
            split: Dataset split ('train', 'val', 'test')
            image_id: Unique image identifier
            
        Returns:
            Tuple of (success, num_elements)
        """
        try:
            # Extract image
            image = sample['preview']
            
            # Convert tensor to PIL Image if needed
            if not isinstance(image, Image.Image):
                if isinstance(image, np.ndarray):
                    image = Image.fromarray(image)
                else:
                    # Assume it's a tensor
                    transform = T.ToPILImage()
                    image = transform(image)
            
            # Get canvas dimensions for normalization
            canvas_width = sample.get('canvas_width', image.width)
            canvas_height = sample.get('canvas_height', image.height)
            
            # Save image
            image_filename = f"image_{image_id:07d}.jpg"
            image_path = self.output_dir / 'images' / split / image_filename
            image.save(image_path, quality=95)
            
            # Extract elements
            element_types = sample.get('type', [])
            lefts = sample.get('left', [])
            tops = sample.get('top', [])
            widths = sample.get('width', [])
            heights = sample.get('height', [])
            angles = sample.get('angle', [])
            
            # Validate element data
            if not element_types or len(element_types) == 0:
                self.stats['empty_annotations'] += 1
                # Create empty label file
                label_filename = f"image_{image_id:07d}.txt"
                label_path = self.output_dir / 'labels' / split / label_filename
                label_path.touch()
                return True, 0
            
            # Ensure all lists have the same length
            num_elements = len(element_types)
            if not (len(lefts) == len(tops) == len(widths) == len(heights) == len(angles) == num_elements):
                print(f"  ⚠ Warning: Inconsistent element data for image {image_id}")
                return False, 0
            
            # Convert annotations to YOLO format
            yolo_annotations = []
            valid_elements = 0
            
            for i in range(num_elements):
                element_type = element_types[i]
                
                # Get class ID (element_type is already an integer 0-4)
                if isinstance(element_type, int):
                    class_id = element_type
                else:
                    # Handle string type names if present
                    class_name_to_id = {name: idx for idx, name in enumerate(self.CLASS_NAMES)}
                    if element_type not in class_name_to_id:
                        print(f"  ⚠ Warning: Unknown element type '{element_type}' in image {image_id}")
                        continue
                    class_id = class_name_to_id[element_type]
                
                # Validate class ID is in valid range
                if not (0 <= class_id < self.NUM_CLASSES):
                    print(f"  ⚠ Warning: Invalid class ID {class_id} in image {image_id}")
                    continue
                
                # Get coordinates (may be in pixel values)
                left = float(lefts[i])
                top = float(tops[i])
                width = float(widths[i])
                height = float(heights[i])
                angle = float(angles[i])
                
                # convert rotated boxes to axis-aligned
                left, top, width, height = self.rotate_bbox_to_axis_aligned(
                    left, top, width, height, angle
                )
                
                # Normalize coordinates if they're in pixel values (> 1.0)
                if left > 1.0 or top > 1.0 or width > 1.0 or height > 1.0:
                    left = left / canvas_width
                    top = top / canvas_height
                    width = width / canvas_width
                    height = height / canvas_height
                
                # Clip bbox to image boundaries before conversion
                # This handles cases where rotation causes boxes to extend beyond canvas
                if left < 0:
                    width = width + left  # reduce width
                    left = 0
                if top < 0:
                    height = height + top  # reduce height
                    top = 0
                if left + width > 1.0:
                    width = 1.0 - left
                if top + height > 1.0:
                    height = 1.0 - top
                
                # Skip if box becomes invalid after clipping
                if width <= 0 or height <= 0:
                    self.stats['invalid_bboxes'] += 1
                    continue
                
                # Convert to YOLO format
                x_center, y_center, w, h = self.convert_bbox_to_yolo(left, top, width, height)
                
                # Validate bounding box
                if not self.validate_bbox(x_center, y_center, w, h):
                    self.stats['invalid_bboxes'] += 1
                    continue
                
                # Final clip to valid range (should already be valid, but just in case)
                x_center = np.clip(x_center, 0.0, 1.0)
                y_center = np.clip(y_center, 0.0, 1.0)
                w = np.clip(w, 0.0, 1.0)
                h = np.clip(h, 0.0, 1.0)
                
                # Add to annotations
                yolo_annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
                
                # Update statistics
                self.stats['class_distribution'][class_id] += 1
                valid_elements += 1
            
            # Save label file
            label_filename = f"image_{image_id:07d}.txt"
            label_path = self.output_dir / 'labels' / split / label_filename
            
            with open(label_path, 'w') as f:
                f.write('\n'.join(yolo_annotations))
            
            return True, valid_elements
            
        except Exception as e:
            print(f"  ✗ Error processing image {image_id}: {e}")
            return False, 0
    
    def split_dataset(self) -> Dict[str, List[int]]:
        """
        Split dataset into train/val/test sets
        
        Returns:
            Dictionary mapping split names to lists of indices
        """
        print("\nSplitting dataset...")
        
        total_samples = len(self.dataset)
        indices = np.arange(total_samples)
        
        # Shuffle with seed for reproducibility
        np.random.seed(self.seed)
        np.random.shuffle(indices)
        
        # Calculate split points
        train_end = int(total_samples * self.train_split)
        val_end = train_end + int(total_samples * self.val_split)
        
        splits = {
            'train': indices[:train_end].tolist(),
            'val': indices[train_end:val_end].tolist(),
            'test': indices[val_end:].tolist()
        }
        
        print(f"  Train: {len(splits['train'])} samples")
        print(f"  Val: {len(splits['val'])} samples")
        print(f"  Test: {len(splits['test'])} samples")
        
        return splits
    
    def convert_dataset(self):
        """Main conversion process"""
        print("\n" + "="*60)
        print("PicCollage to YOLO Format Conversion")
        print("="*60)
        
        # Load dataset
        self.load_dataset()
        
        # Create directory structure
        self.create_directory_structure()
        
        # Split dataset
        splits = self.split_dataset()
        
        # Process each split
        print("\nProcessing samples...")
        image_id = 0
        
        for split_name, indices in splits.items():
            print(f"\n{split_name.upper()} SET:")
            
            for idx in tqdm(indices, desc=f"  Processing {split_name}"):
                sample = self.dataset[idx]
                success, num_elements = self.process_sample(sample, split_name, image_id)
                
                if success:
                    self.stats['total_images'] += 1
                    self.stats['total_elements'] += num_elements
                    self.stats['elements_per_image'].append(num_elements)
                
                image_id += 1
        
        print("\n✓ Dataset conversion completed!")
    
    def create_yaml_config(self):
        """Create YOLO dataset configuration YAML file"""
        print("\nCreating dataset configuration YAML...")
        
        config = {
            'path': str(self.output_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': len(self.CLASS_NAMES),
            'names': {i: name for i, name in enumerate(self.CLASS_NAMES)}
        }
        
        yaml_path = self.output_dir / 'piccollage.yaml'
        
        with open(yaml_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        print(f"✓ Configuration saved to {yaml_path}")
    
    def print_statistics(self):
        """Print dataset statistics"""
        print("\n" + "="*60)
        print("DATASET STATISTICS")
        print("="*60)
        
        print(f"\nTotal Images: {self.stats['total_images']}")
        print(f"Total Elements: {self.stats['total_elements']}")
        print(f"Empty Annotations: {self.stats['empty_annotations']}")
        print(f"Invalid Bounding Boxes: {self.stats['invalid_bboxes']}")
        
        if self.stats['elements_per_image']:
            elements_per_img = np.array(self.stats['elements_per_image'])
            print(f"\nElements per Image:")
            print(f"  Mean: {elements_per_img.mean():.2f}")
            print(f"  Median: {np.median(elements_per_img):.0f}")
            print(f"  Min: {elements_per_img.min():.0f}")
            print(f"  Max: {elements_per_img.max():.0f}")
        
        print(f"\nClass Distribution:")
        total_elements = sum(self.stats['class_distribution'].values())
        
        for class_id in range(len(self.CLASS_NAMES)):
            class_name = self.CLASS_NAMES[class_id]
            count = self.stats['class_distribution'].get(class_id, 0)
            percentage = (count / total_elements * 100) if total_elements > 0 else 0
            print(f"  {class_id}: {class_name:20s} {count:6d} ({percentage:5.2f}%)")
        
        print("\n" + "="*60)
    
    def validate_dataset(self):
        """Validate the converted dataset"""
        print("\nValidating converted dataset...")
        
        issues = []
        
        for split in ['train', 'val', 'test']:
            img_dir = self.output_dir / 'images' / split
            label_dir = self.output_dir / 'labels' / split
            
            images = sorted(img_dir.glob('*.jpg'))
            labels = sorted(label_dir.glob('*.txt'))
            
            # Check if counts match
            if len(images) != len(labels):
                issues.append(f"{split}: Image-label count mismatch ({len(images)} vs {len(labels)})")
            
            # Check if filenames match
            img_names = {img.stem for img in images}
            label_names = {label.stem for label in labels}
            
            if img_names != label_names:
                missing_labels = img_names - label_names
                missing_images = label_names - img_names
                
                if missing_labels:
                    issues.append(f"{split}: Missing labels for {len(missing_labels)} images")
                if missing_images:
                    issues.append(f"{split}: Missing images for {len(missing_images)} labels")
        
        if issues:
            print("  ⚠ Validation Issues Found:")
            for issue in issues:
                print(f"    - {issue}")
        else:
            print("  ✓ Validation passed! All image-label pairs match.")
    
    def run(self):
        """Run the complete conversion pipeline"""
        try:
            # Convert dataset
            self.convert_dataset()
            
            # Create YAML config
            self.create_yaml_config()
            
            # Print statistics
            self.print_statistics()
            
            # Validate dataset
            self.validate_dataset()
            
            print("\n" + "="*60)
            print("✓ CONVERSION COMPLETED SUCCESSFULLY!")
            print("="*60)
            print(f"\nDataset location: {self.output_dir.absolute()}")
            print(f"Config file: {self.output_dir / 'piccollage.yaml'}")
            print("\nYou can now train YOLO with:")
            print(f"  yolo detect train data={self.output_dir / 'piccollage.yaml'} model=yolov13s.pt")
            
        except Exception as e:
            print(f"\n✗ Error during conversion: {e}")
            raise


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Convert PicCollage dataset to YOLO format",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--dataset-name',
        type=str,
        default="WalkerHsu/DLCV2025_final_project_piccollage",
        help='HuggingFace dataset name'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default="./datasets/piccollage_yolo",
        help='Output directory for converted dataset'
    )
    
    parser.add_argument(
        '--train-split',
        type=float,
        default=0.8,
        help='Training set ratio (default: 0.8)'
    )
    
    parser.add_argument(
        '--val-split',
        type=float,
        default=0.1,
        help='Validation set ratio (default: 0.1)'
    )
    
    parser.add_argument(
        '--test-split',
        type=float,
        default=0.1,
        help='Test set ratio (default: 0.1)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    # Create converter
    converter = PicCollageToYOLO(
        dataset_name=args.dataset_name,
        output_dir=args.output_dir,
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=args.test_split,
        seed=args.seed
    )
    
    # Run conversion
    converter.run()


if __name__ == "__main__":
    main()
