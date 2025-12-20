"""
Visualize YOLO Dataset with Bounding Boxes

This script loads images from the YOLO dataset and draws bounding boxes
based on the label files, then saves the visualizations to a folder.
"""

import os
import random
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm


class YOLOVisualizer:
    """Visualize YOLO dataset with bounding boxes"""
    
    # Class names and colors
    CLASS_NAMES = ['SvgElement', 'TextElement', 'ImageElement', 'ColoredBackground', 'SvgMaskElement']
    
    # Define colors for each class (BGR format for OpenCV)
    COLORS = [
        (255, 0, 0),      # Blue for SvgElement
        (0, 255, 0),      # Green for TextElement
        (0, 0, 255),      # Red for ImageElement
        (255, 255, 0),    # Cyan for ColoredBackground
        (255, 0, 255),    # Magenta for SvgMaskElement
    ]
    
    def __init__(
        self,
        dataset_dir: str = "./datasets/piccollage_yolo",
        output_dir: str = "./visualizations",
        split: str = "train",
        num_images: int = 10,
        seed: int = 42
    ):
        """
        Initialize the visualizer
        
        Args:
            dataset_dir: Path to YOLO dataset directory
            output_dir: Output directory for visualizations
            split: Dataset split to visualize ('train', 'val', 'test')
            num_images: Number of images to visualize
            seed: Random seed for reproducibility
        """
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.split = split
        self.num_images = num_images
        self.seed = seed
        
        # Set random seed
        random.seed(self.seed)
        np.random.seed(self.seed)
        
        # Paths
        self.images_dir = self.dataset_dir / 'images' / split
        self.labels_dir = self.dataset_dir / 'labels' / split
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def load_yolo_annotations(self, label_path: Path) -> list:
        """
        Load YOLO format annotations from label file
        
        Args:
            label_path: Path to label file
            
        Returns:
            List of tuples (class_id, x_center, y_center, width, height)
        """
        annotations = []
        
        if not label_path.exists():
            return annotations
        
        with open(label_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) != 5:
                    continue
                
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                annotations.append((class_id, x_center, y_center, width, height))
        
        return annotations
    
    def yolo_to_corners(
        self,
        x_center: float,
        y_center: float,
        width: float,
        height: float,
        img_width: int,
        img_height: int
    ) -> tuple:
        """
        Convert YOLO format to corner coordinates in pixels
        
        Args:
            x_center: Center X coordinate (0-1)
            y_center: Center Y coordinate (0-1)
            width: Box width (0-1)
            height: Box height (0-1)
            img_width: Image width in pixels
            img_height: Image height in pixels
            
        Returns:
            Tuple of (x1, y1, x2, y2) in pixel coordinates
        """
        # Convert normalized coordinates to pixels
        x_center_px = x_center * img_width
        y_center_px = y_center * img_height
        width_px = width * img_width
        height_px = height * img_height
        
        # Calculate corners
        x1 = int(x_center_px - width_px / 2)
        y1 = int(y_center_px - height_px / 2)
        x2 = int(x_center_px + width_px / 2)
        y2 = int(y_center_px + height_px / 2)
        
        return x1, y1, x2, y2
    
    def draw_bbox(
        self,
        image: np.ndarray,
        class_id: int,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        thickness: int = 2
    ):
        """
        Draw bounding box on image
        
        Args:
            image: Image array (BGR format)
            class_id: Class ID
            x1, y1: Top-left corner
            x2, y2: Bottom-right corner
            thickness: Line thickness
        """
        # Get color
        color = self.COLORS[class_id % len(self.COLORS)]
        
        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        
        # Prepare label text
        label = self.CLASS_NAMES[class_id]
        
        # Get text size
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, font_thickness
        )
        
        # Draw label background
        cv2.rectangle(
            image,
            (x1, y1 - text_height - baseline - 5),
            (x1 + text_width + 5, y1),
            color,
            -1
        )
        
        # Draw label text
        cv2.putText(
            image,
            label,
            (x1 + 2, y1 - baseline - 2),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA
        )
    
    def visualize_image(self, image_path: Path) -> bool:
        """
        Visualize single image with bounding boxes
        
        Args:
            image_path: Path to image file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"  ⚠ Failed to load image: {image_path}")
                return False
            
            img_height, img_width = image.shape[:2]
            
            # Load annotations
            label_path = self.labels_dir / f"{image_path.stem}.txt"
            annotations = self.load_yolo_annotations(label_path)
            
            # Draw bounding boxes
            for class_id, x_center, y_center, width, height in annotations:
                # Convert to corner coordinates
                x1, y1, x2, y2 = self.yolo_to_corners(
                    x_center, y_center, width, height,
                    img_width, img_height
                )
                
                # Draw bbox
                self.draw_bbox(image, class_id, x1, y1, x2, y2)
            
            # Save visualization
            output_path = self.output_dir / f"{image_path.stem}_viz.jpg"
            cv2.imwrite(str(output_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            return True
            
        except Exception as e:
            print(f"  ✗ Error visualizing {image_path}: {e}")
            return False
    
    def run(self):
        """Run visualization process"""
        print("\n" + "="*60)
        print("YOLO Dataset Visualization")
        print("="*60)
        
        # Get all images
        image_files = sorted(self.images_dir.glob('*.jpg'))
        
        if not image_files:
            print(f"✗ No images found in {self.images_dir}")
            return
        
        print(f"\nFound {len(image_files)} images in {self.split} split")
        
        # Sample random images
        if len(image_files) > self.num_images:
            selected_images = random.sample(image_files, self.num_images)
        else:
            selected_images = image_files
            print(f"  Using all {len(selected_images)} images (less than {self.num_images} requested)")
        
        print(f"Visualizing {len(selected_images)} images...\n")
        
        # Process images
        success_count = 0
        for image_path in tqdm(selected_images, desc="Processing"):
            if self.visualize_image(image_path):
                success_count += 1
        
        print(f"\n✓ Successfully visualized {success_count}/{len(selected_images)} images")
        print(f"✓ Visualizations saved to: {self.output_dir.absolute()}")
        print("="*60 + "\n")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Visualize YOLO dataset with bounding boxes"
    )
    
    parser.add_argument(
        '--dataset-dir',
        type=str,
        default="./datasets/piccollage_yolo",
        help='Path to YOLO dataset directory'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default="./visualizations",
        help='Output directory for visualizations'
    )
    
    parser.add_argument(
        '--split',
        type=str,
        default="train",
        choices=['train', 'val', 'test'],
        help='Dataset split to visualize'
    )
    
    parser.add_argument(
        '--num-images',
        type=int,
        default=500,
        help='Number of images to visualize'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    # Create visualizer
    visualizer = YOLOVisualizer(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        split=args.split,
        num_images=args.num_images,
        seed=args.seed
    )
    
    # Run visualization
    visualizer.run()


if __name__ == "__main__":
    main()
