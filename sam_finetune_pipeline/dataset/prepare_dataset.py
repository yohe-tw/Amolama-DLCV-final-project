"""
PicCollage to SAM format conversion script.
"""

import os
import json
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

import argparse
from scipy.spatial import ConvexHull
from PIL import ImageDraw, ImageFont


def load_datas(dataset_name: str):
    """Load dataset from HuggingFace"""
    print(f"Loading dataset: {dataset_name}...")
    
    try:
        dataset = load_dataset(dataset_name)
        print(f"✓ Dataset loaded successfully")
        print(f"  Available splits: {list(dataset.keys())}")
        if 'train' in dataset:
            dataset = dataset['train']
            print(f"  Total samples: {len(dataset)}")
        else:
            raise ValueError("Dataset must contain 'train' split")
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        raise RuntimeError("Failed to load dataset from HuggingFace")
    return dataset

class PicCollageToSAM:
    """Convert PicCollage dataset to SAM format"""
    def __init__(self, dataset_name: str, output_dir: str, save_bboxes: bool = True, amodal: bool = False):
        self.dataset_name = dataset_name
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.masks_dir = self.output_dir / "masks"
        self.bboxes_dir = self.output_dir / "bboxes"
        self.save_bboxes = save_bboxes
        self.amodal = amodal

    def convert(self):
        """Convert entire dataset"""
        dataset = load_datas(self.dataset_name)
        
        # Create output directories
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.masks_dir.mkdir(parents=True, exist_ok=True)
        if self.save_bboxes:
            self.bboxes_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nConverting {len(dataset)} samples...")
        for idx, sample in enumerate(tqdm(dataset, desc="Converting samples")):
            try:
                self.convert_sample(sample, idx)
            except Exception as e:
                print(f"\n✗ Error processing sample {idx}: {e}")
                continue
            self.create_visualize(idx, size=(sample['canvas_width'], sample['canvas_height']))
        
        print(f"\n✓ Conversion complete!")
        print(f"  Images saved to: {self.images_dir}")
        print(f"  Masks saved to: {self.masks_dir}")
    
    def convert_sample(self, sample: Dict, image_id: int):
        """Convert a single sample to SAM format"""
        # Get preview image
        preview_image = sample['preview']
        if not isinstance(preview_image, Image.Image):
            if isinstance(preview_image, np.ndarray):
                preview_image = Image.fromarray(preview_image)
            else:
                transform = T.ToPILImage()
                preview_image = transform(preview_image)
                # resize to canvas size
        
        preview_image = preview_image.resize((sample['canvas_width'], sample['canvas_height']))
        
        # Convert to RGB if needed
        if preview_image.mode != 'RGB':
            preview_image = preview_image.convert('RGB')
        
        # Get segmentation images (RGBA format)
        seg_images = sample['image']  # List of RGBA images
        if not isinstance(seg_images, list):
            seg_images = [seg_images]
        
        # Convert to PIL images
        pil_images = []
        for img in seg_images:
            if not isinstance(img, Image.Image):
                if isinstance(img, np.ndarray):
                    img = Image.fromarray(img)
                else:
                    transform = T.ToPILImage()
                    img = transform(img)
            pil_images.append(img)
        
        # Get transformation parameters
        # top = sample.get('top', [0] * len(pil_images))
        # left = sample.get('left', [0] * len(pil_images))
        # width = sample.get('width', [img.width for img in pil_images])
        # height = sample.get('height', [img.height for img in pil_images])
        # angle = sample.get('angle', [0] * len(pil_images))
        top = sample['top']
        left = sample['left']
        width = sample['width']
        height = sample['height']
        angle = sample['angle']

        # Get binary masks for each instance
        binary_masks = self.partition_sample(preview_image, pil_images, top, left, width, height, angle, amodal=self.amodal)

        # Filter out empty masks and compute bboxes
        valid_masks = []
        bboxes = []
        
        for mask in binary_masks:
            if mask.sum() > 0:
                valid_masks.append(mask)
                # Compute bbox from mask (x1, y1, x2, y2 in pixel coordinates)
                rows = np.any(mask, axis=1)
                cols = np.any(mask, axis=0)
                y1, y2 = np.where(rows)[0][[0, -1]]
                x1, x2 = np.where(cols)[0][[0, -1]]
                # Compute rotated bounding box
                # Get all points on the mask boundary
                points = np.column_stack(np.where(mask > 0))
                if len(points) > 0:
                    # Find convex hull and compute minimum area bounding box
                    try:
                        hull = ConvexHull(points)
                        hull_points = points[hull.vertices]
                        # Use axis-aligned bbox as approximation (simpler approach)
                        y_coords = hull_points[:, 0]
                        x_coords = hull_points[:, 1]
                        x1, x2 = int(x_coords.min()), int(x_coords.max())
                        y1, y2 = int(y_coords.min()), int(y_coords.max())
                    except:
                        # Fallback to axis-aligned bbox
                        x1, x2 = int(x1), int(x2)
                        y1, y2 = int(y1), int(y2)
                else:
                    x1, x2 = int(x1), int(x2)
                    y1, y2 = int(y1), int(y2)
                bboxes.append([x1, y1, x2, y2])
        if not valid_masks:
            print(f"\nWarning: No valid masks found for sample {image_id}")
            return
        
        # Save preview image
        image_filename = f"{image_id:06d}.png"
        image_path = self.images_dir / image_filename
        preview_image.save(image_path, quality=95)
        
        # Save bboxes as JSON
        if self.save_bboxes:
            bbox_filename = f"{image_id:06d}.json"
            bbox_path = self.bboxes_dir / bbox_filename
            bbox_data = {
                "image_id": image_id,
                "num_instances": len(valid_masks),
                "bboxes": bboxes,  # List of [x1, y1, x2, y2] for each instance
            }
            with open(bbox_path, 'w') as f:
                json.dump(bbox_data, f, indent=2)
        
        # Save each instance mask separately
        for instance_id, mask in enumerate(valid_masks):
            # Save individual mask as PNG (0 or 255 values)
            mask_filename = f"{image_id:06d}_{instance_id:02d}.png"
            mask_path = self.masks_dir / mask_filename
            mask_image = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
            mask_image.save(mask_path)

    def full_image_layer(self, layer: Image.Image, top: int, left: int, angle: float, canvas_size: Tuple[int, int]) -> Image.Image:
        """
        Place a layer on a full-size transparent canvas.
        
        Args:
            layer: The layer image (RGBA)
            top: Y coordinate of the layer's top-left corner
            left: X coordinate of the layer's top-left corner
            angle: Rotation angle in degrees (clockwise)
            canvas_size: (width, height) of the canvas
        
        Returns:
            Full-size RGBA image with the layer placed correctly
        """
        # Create full size transparent canvas
        full_layer = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
        
        center_x, center_y = left + layer.width // 2, top + layer.height // 2
        if angle != 0:
            # angle the layer (PIL rotates counter-clockwise, so negate for clockwise)
            angled_layer = layer.rotate(-angle, expand=True, resample=Image.BICUBIC)
        else:
            angled_layer = layer
        paste_x, paste_y = center_x - angled_layer.width // 2, center_y - angled_layer.height // 2
        
        # The top/left coordinates are for the bounding box after rotation
        # Simply paste at those coordinates
        full_layer.paste(angled_layer, (paste_x, paste_y), angled_layer)

        return full_layer

    def partition_sample(self, image: Image.Image, image_list: List[Image.Image], 
                        top: List[int], left: List[int], width: List[int], height: List[int], angle: List[float],
                        amodal: bool = False) -> List[np.ndarray]:
        """
        Partition overlapping RGBA images into binary masks.
        Process from back to front to handle occlusions correctly.
        
        Args:
            image: The preview/canvas image
            image_list: List of layer images (back to front order)
            top: List of top coordinates
            left: List of left coordinates
            width: List of widths
            height: List of heights
            angle: List of rotation angles
            amodal: If True, create amodal masks (full object including occluded parts).
                   If False, create modal masks (only visible parts, occlusions removed).
        
        Returns:
            List of binary masks (front to back order)
        """
        canvas_size = image.size  # (width, height)
        binary_masks = []

        # Process from back to front
        for img, t, l, w, h, r in zip(image_list[::-1], top[::-1], left[::-1], width[::-1], height[::-1], angle[::-1]):
            t, l, w, h, r = int(t), int(l), int(w), int(h), float(r)
            # Ensure RGBA format
            if img.mode != 'RGBA':
                img = img.convert('RGBA')

            img = img.resize((w, h))
            
            # Create full-size image layer
            full_img = self.full_image_layer(img, t, l, r, canvas_size)

            # Extract alpha channel and create binary mask
            alpha = np.array(full_img.split()[-1])
            binary_mask = (alpha > 0).astype(np.uint8)
            
            if not amodal:
                # Modal segmentation: Remove overlapping regions with masks already processed (those in front)
                for front_mask in binary_masks:
                    binary_mask = binary_mask * (1 - front_mask)
            # If amodal=True, keep the full mask without removing occlusions
            
            binary_masks.append(binary_mask)
        
        # Reverse to get front to back order
        binary_masks = binary_masks[::-1]
        
        return binary_masks

    def create_visualize(self, sample_id: int, size):
        """
        Create visualization for a sample.
        Paste the binary masks onto the preview image with colors corresponding to instance annotations.
        Also draw bounding boxes on the visualization.
        """
        # Load the original image
        image_path = self.images_dir / f"{sample_id:06d}.png"
        if not image_path.exists():
            print(f"Image not found: {image_path}")
            return
        
        image = Image.open(image_path).convert('RGB')
        image = image.resize(size)
        vis_image = np.array(image).copy()
        
        # Load all masks for this sample
        mask_files = sorted(self.masks_dir.glob(f"{sample_id:06d}_*.png"))
        
        if not mask_files:
            print(f"No masks found for sample {sample_id}")
            return
        
        # Load bboxes if available
        bboxes = []
        if self.save_bboxes:
            bbox_path = self.bboxes_dir / f"{sample_id:06d}.json"
            if bbox_path.exists():
                with open(bbox_path, 'r') as f:
                    bbox_data = json.load(f)
                    bboxes = bbox_data.get('bboxes', [])
        
        # Generate distinct colors for each instance
        np.random.seed(sample_id)  # For reproducibility
        colors = []
        for i in range(len(mask_files)):
            # Generate random bright colors
            color = np.random.randint(50, 255, size=3, dtype=np.uint8)
            colors.append(color)
        
        # Overlay each mask with its color
        alpha = 0.8  # Transparency factor
        for i, mask_file in enumerate(mask_files):
            # Load mask
            mask = np.array(Image.open(mask_file))
            mask_bool = mask > 0
            
            # Apply colored overlay
            for c in range(3):
                vis_image[:, :, c] = np.where(
                    mask_bool,
                    vis_image[:, :, c] * (1 - alpha) + colors[i][c] * alpha,
                    vis_image[:, :, c]
                )
        
        # Draw bounding boxes
        if bboxes:
            vis_image_pil = Image.fromarray(vis_image.astype(np.uint8))
            draw = ImageDraw.Draw(vis_image_pil)
            
            for i, bbox in enumerate(bboxes):
                x1, y1, x2, y2 = bbox
                # Draw bbox rectangle
                draw.rectangle([x1, y1, x2, y2], outline=tuple(colors[i].tolist()), width=2)
                # Draw instance label with small font
                label = f"#{i}"
                try:
                    font = ImageFont.load_default()
                except:
                    font = None
                draw.text((x1 + 2, y1 + 2), label, fill=tuple(colors[i].tolist()), font=font)
            
            vis_image = np.array(vis_image_pil)
        
        # Save visualization
        vis_dir = self.output_dir / "visualizations"
        vis_dir.mkdir(exist_ok=True)
        vis_path = vis_dir / f"{sample_id:06d}_vis.png"
        
        vis_image_pil = Image.fromarray(vis_image.astype(np.uint8))
        vis_image_pil.save(vis_path, quality=95)
        
        # print(f"Visualization saved to: {vis_path}")
        return vis_image_pil

def main():
    """Main entry point"""
    
    parser = argparse.ArgumentParser(
        description="Convert PicCollage dataset to SAM format"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="WalkerHsu/DLCV2025_final_project_piccollage",
        help="HuggingFace dataset name"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./sam_dataset",
        help="Output directory for converted dataset"
    )
    parser.add_argument(
        "--save_bboxes",
        action="store_true",
        default=True,
        help="Save bounding boxes extracted from masks"
    )
    parser.add_argument(
        "--amodal",
        action="store_true",
        default=False,
        help="Create amodal masks (full object including occluded parts) instead of modal masks (only visible parts)"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("PicCollage to SAM Format Converter")
    print("=" * 60)
    print(f"Mode: {'Amodal' if args.amodal else 'Modal'} Segmentation")
    if args.amodal:
        print("  → Masks include full objects (occluded parts visible)")
    else:
        print("  → Masks show only visible parts (occlusions removed)")
    print()
    
    # Convert dataset
    converter = PicCollageToSAM(
        dataset_name=args.dataset,
        output_dir=args.output_dir,
        save_bboxes=args.save_bboxes,
        amodal=args.amodal
    )
    converter.convert()
    
    print("\n✓ Dataset preparation complete!")

if __name__ == "__main__":
    main()
