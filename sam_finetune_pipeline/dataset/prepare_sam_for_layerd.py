"""
PicCollage to SAM format conversion script.
"""

import os
import json
import yaml
import shutil
import math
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

def rotated_bbox_from_aabb(x1, y1, x2, y2, angle_deg, cx, cy):
    """
    Compute tight axis-aligned bbox after rotation.

    Args:
        (x1, y1, x2, y2): axis-aligned bbox BEFORE rotation
        angle_deg: rotation angle in degrees (clockwise, same as your pipeline)
        cx, cy: rotation center

    Returns:
        rotated bbox (x1, y1, x2, y2)
    """
    if angle_deg == 0:
        return x1, y1, x2, y2

    theta = -math.radians(angle_deg)  # PIL rotates CCW, you used -angle earlier
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    corners = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2],
    ], dtype=np.float32)

    # translate to center
    corners[:, 0] -= cx
    corners[:, 1] -= cy

    # rotate
    x_rot = cos_t * corners[:, 0] - sin_t * corners[:, 1]
    y_rot = sin_t * corners[:, 0] + cos_t * corners[:, 1]

    # translate back
    x_rot += cx
    y_rot += cy

    x_min = int(np.floor(x_rot.min()))
    x_max = int(np.ceil(x_rot.max()))
    y_min = int(np.floor(y_rot.min()))
    y_max = int(np.ceil(y_rot.max()))

    return x_min, y_min, x_max, y_max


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
        self.CANDIDATE_BACKGROUNDS = np.array([
            [0, 0, 0],
            [255, 255, 255],
            [255, 0, 255],   # magenta
            [0, 255, 0],     # green
            [0, 255, 255],   # cyan
            [255, 255, 0],   # yellow
        ], dtype=np.float32)

    def convert(self, visualize: bool = False, visualization_interval: int = 10):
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
            if visualize and idx % visualization_interval == 0:
                self.create_visualize(idx, size=(sample['canvas_width'], sample['canvas_height']))
        
        print(f"\n✓ Conversion complete!")
        print(f"  Images saved to: {self.images_dir}")
        print(f"  Masks saved to: {self.masks_dir}")
    
    def convert_sample(self, sample: Dict, image_id: int):
        """Convert a single sample to SAM format with layer decomposition"""
        # Get preview image as background
        preview_image = sample['preview']
        if not isinstance(preview_image, Image.Image):
            if isinstance(preview_image, np.ndarray):
                preview_image = Image.fromarray(preview_image)
            else:
                transform = T.ToPILImage()
                preview_image = transform(preview_image)
        
        canvas_size = (sample['canvas_width'], sample['canvas_height'])
        preview_image = preview_image.resize(canvas_size)
        
        # Convert to RGB if needed
        if preview_image.mode != 'RGB':
            preview_image = preview_image.convert('RGB')
        
        # Get segmentation images (RGBA format) - list of instances
        seg_images = sample['image']  # List of RGBA images
        if not isinstance(seg_images, list):
            seg_images = [seg_images]
        
        # Convert to PIL images (batch conversion for efficiency)
        pil_images = []
        transform = T.ToPILImage()
        for img in seg_images:
            if isinstance(img, Image.Image):
                pil_images.append(img)
            elif isinstance(img, np.ndarray):
                pil_images.append(Image.fromarray(img))
            else:
                pil_images.append(transform(img))
        
        # Get transformation parameters (lists with same length as images)
        top = sample['top']
        left = sample['left']
        width = sample['width']
        height = sample['height']
        angle = sample['angle']
        
        # Convert numpy arrays/scalars to lists, handling 0-dimensional arrays
        def to_list(x):
            if isinstance(x, list):
                return [float(item) if isinstance(item, (np.integer, np.floating)) else item for item in x]
            elif isinstance(x, np.ndarray):
                if x.ndim == 0:
                    return [float(x)]
                else:
                    return [float(item) if isinstance(item, (np.integer, np.floating)) else item for item in x.tolist()]
            elif isinstance(x, (np.integer, np.floating)):
                return [float(x)]
            else:
                return [x]
        
        top = to_list(top)
        left = to_list(left)
        width = to_list(width)
        height = to_list(height)
        angle = to_list(angle)
        
        # Verify all lists have same length
        n_instances = len(pil_images)
        assert len(top) == n_instances, f"top length {len(top)} != images length {n_instances}"
        assert len(left) == n_instances, f"left length {len(left)} != images length {n_instances}"
        assert len(width) == n_instances, f"width length {len(width)} != images length {n_instances}"
        assert len(height) == n_instances, f"height length {len(height)} != images length {n_instances}"
        assert len(angle) == n_instances, f"angle length {len(angle)} != images length {n_instances}"
        
        # Preprocess the images to get everything match the annotated width, height, angle
        converted_images = []
        for i in range(n_instances):
            pil_images[i] = pil_images[i].resize((int(width[i]), int(height[i])))
            converted_images.append(self.full_image_layer(pil_images[i], int(top[i]), int(left[i]), float(angle[i]), canvas_size))
        
        # Group instances into layers
        gt_layers, input_images, gt_masks, layer_instances = self.group_instances_into_layers(converted_images)
        
        # Pre-compute alpha channels for all converted images (cache to avoid repeated getchannel calls)
        alpha_channels = [np.array(img.getchannel("A"), dtype=np.uint8) for img in converted_images]
        
        # Pre-compute front layer masks for occlusion removal (only if not amodal)
        occlusion_masks = {}
        if not self.amodal:
            # Build occlusion masks: for each layer, combine all front layer masks
            for layer_idx in range(len(layer_instances)):
                occlusion_mask = np.zeros(canvas_size[::-1], dtype=np.uint8)  # height, width
                for front_layer_idx in range(layer_idx + 1, len(layer_instances)):
                    for front_inst_idx in layer_instances[front_layer_idx]:
                        occlusion_mask = np.maximum(occlusion_mask, alpha_channels[front_inst_idx] > 0)
                occlusion_masks[layer_idx] = occlusion_mask
        
        # Save each layer as a separate SAM dataset entry
        for layer_idx, layer_image in enumerate(gt_layers):
            # Get instances in this layer
            instance_indices = layer_instances[layer_idx]
            
            # Convert layer image to RGB (alpha=0 -> black)
            # This is the input image: composite of instances in this layer (no occlusions from other layers)
            layer_rgb = self.rgba_to_rgb(layer_image)
            
            # Save layer image
            image_filename = f"{image_id:06d}_{layer_idx:02d}.png"
            image_path = self.images_dir / image_filename
            layer_rgb.save(image_path, quality=95)
            
            # Extract individual instance masks and compute bboxes
            instance_masks = []
            instance_bboxes = []
            
            # Get occlusion mask for this layer (if not amodal)
            layer_occlusion_mask = occlusion_masks.get(layer_idx)
            
            for inst_idx in instance_indices:
                # Use cached alpha channel instead of split()
                binary_mask = (alpha_channels[inst_idx] > 0).astype(np.uint8)
                
                # Remove occlusions from instances in front (in later layers)
                if not self.amodal and layer_occlusion_mask is not None:
                    binary_mask = binary_mask * (1 - layer_occlusion_mask)
                
                # Check if mask is non-empty
                mask_sum = binary_mask.sum()
                if mask_sum > 0:
                    instance_masks.append(binary_mask)
                    
                    # Optimized bbox computation using vectorized operations
                    rows = np.any(binary_mask, axis=1)
                    cols = np.any(binary_mask, axis=0)
                    if rows.any() and cols.any():
                        # Use argmax/argmin for faster computation
                        y_indices = np.flatnonzero(rows)
                        x_indices = np.flatnonzero(cols)
                        y1, y2 = int(y_indices[0]), int(y_indices[-1])
                        x1, x2 = int(x_indices[0]), int(x_indices[-1])
                        
                        # Compute rotated bbox
                        # rotation center must match full_image_layer logic
                        cx = left[inst_idx] + width[inst_idx] // 2
                        cy = top[inst_idx] + height[inst_idx] // 2
                        angle_deg = angle[inst_idx]

                        x1, y1, x2, y2 = rotated_bbox_from_aabb(
                            x1, y1, x2, y2,
                            angle_deg=angle_deg,
                            cx=cx,
                            cy=cy
                        )

                        instance_bboxes.append([x1, y1, x2, y2])
            
            # Save masks
            for inst_mask_idx, mask in enumerate(instance_masks):
                mask_filename = f"{image_id:06d}_{layer_idx:02d}_{inst_mask_idx:02d}.png"
                mask_path = self.masks_dir / mask_filename
                mask_image = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
                mask_image.save(mask_path)
            
            # Save bboxes
            if self.save_bboxes and instance_bboxes:
                bbox_filename = f"{image_id:06d}_{layer_idx:02d}.json"
                bbox_path = self.bboxes_dir / bbox_filename
                bbox_data = {
                    "image_id": image_id,
                    "layer_id": layer_idx,
                    "num_instances": len(instance_bboxes),
                    "bboxes": instance_bboxes,
                }
                with open(bbox_path, 'w') as f:
                    json.dump(bbox_data, f, indent=2)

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

    def rgba_to_rgb(self, rgba_image: Image.Image) -> Image.Image:
        if rgba_image.mode != 'RGBA':
            rgba_image = rgba_image.convert('RGBA')

        rgba_np = np.array(rgba_image, dtype=np.float32)
        alpha = rgba_np[..., 3:4] / 255.0

        fg_mean = self.compute_fg_mean_rgb(rgba_image)
        bg_color = self.choose_bg_color(fg_mean)

        rgb = rgba_np[..., :3]
        bg = bg_color.reshape(1, 1, 3)  # More efficient than [None, None, :]

        # Vectorized composition
        composed = rgb * alpha + bg * (1 - alpha)
        # bg_noise = np.random.normal(0, 1.0, size=rgb.shape)
        # composed = composed + bg_noise * (1 - alpha)
        composed = np.clip(composed, 0, 255).astype(np.uint8)

        return Image.fromarray(composed, mode='RGB')

    def group_instances_into_layers(self, converted_images: List[Image.Image]) -> Tuple[List[Image.Image], List[Image.Image], List[Image.Image], List[List[int]]]:
        """
        Group instances into layers based on occlusion detection.
        
        Algorithm:
        - current_layer = empty image
        - for inst in instances (from back to front):
            if any(current_layer * inst):  # overlap detected
                break  # start new layer
            else:
                current_layer.paste(inst)
        
        Args:
            converted_images: List of instance images (back to front order)
        
        Returns:
            gt_layers: List of layer images (RGBA)
            input_images: List of input images (stacked layers from back to front)
            gt_masks: List of layer masks
            layer_instances: List of lists, each containing instance indices in that layer
        """
        input_images = []
        gt_layers = []
        gt_masks = []
        layer_instances = []  # Track which instances belong to which layer
        canvas_size = converted_images[0].size
        current_layer = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
        current_image = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
        current_alpha = np.zeros((canvas_size[1], canvas_size[0]), dtype=np.uint8)  # height, width
        current_layer_instances = []  # Track instances in current layer

        # Pre-compute alpha masks once (avoid repeated getchannel calls)
        alpha_masks = [
            (np.array(img.getchannel("A"), dtype=np.uint8) > 0).astype(np.uint8)
            for img in converted_images
        ]
        
        # Process from front to back (reverse order)
        n_instances = len(converted_images)
        for idx, image in enumerate(converted_images[::-1]):
            original_idx = n_instances - 1 - idx  # Original index in back-to-front order
            
            # Check for overlap with current layer
            # Ensure shapes match for bitwise operation
            alpha_mask = alpha_masks[original_idx]
            if current_alpha.shape != alpha_mask.shape:
                # If shapes don't match, assume overlap (start new layer)
                overlap = True
            else:
                overlap = np.any(current_alpha & alpha_mask)
            
            if not overlap:  # if no overlap, add to current layer
                current_layer = Image.alpha_composite(current_layer, image)
                # Update alpha directly from the composite result (more efficient)
                current_alpha = np.array(current_layer.getchannel("A"), dtype=np.uint8)
                current_layer_instances.append(original_idx)
            else:
                # Start new layer
                if current_layer_instances:  # Save previous layer if it has instances
                    gt_layers.append(current_layer.copy())
                    # Use current_alpha directly (already computed)
                    mask = (current_alpha > 127).astype(np.uint8)  # threshold at 127 instead of 0.5
                    gt_masks.append(mask)
                    layer_instances.append(current_layer_instances.copy())
                
                # Start new layer with current instance
                current_layer = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
                current_layer = Image.alpha_composite(current_layer, image)
                current_alpha = np.array(current_layer.getchannel("A"), dtype=np.uint8)
                current_layer_instances = [original_idx]

        # Save the last layer
        if current_layer_instances:
            gt_layers.append(current_layer.copy())
            # Use current_alpha directly (already computed)
            mask = (current_alpha > 127).astype(np.uint8)  # threshold at 127 instead of 0.5
            gt_masks.append(mask)
            layer_instances.append(current_layer_instances.copy())
        
        # Create input images by stacking layers from back to front
        # Reuse current_image instead of creating new one each time
        current_image = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
        for layer in gt_layers[::-1]:
            # create gt images by stacking the layers from back to front
            current_image = Image.alpha_composite(current_image, layer)
            input_images.append(current_image.copy())
        input_images = input_images[::-1]  # reverse the list to get the correct order
        
        return gt_layers, input_images, gt_masks, layer_instances

    def compute_fg_mean_rgb(self, rgba: Image.Image, max_samples=5000):
        rgba_np = np.array(rgba)
        alpha = rgba_np[..., 3] > 0
        
        if not alpha.any():
            return np.array([128, 128, 128], dtype=np.float32)
        
        fg_pixels = rgba_np[alpha, :3]

        if len(fg_pixels) > max_samples:
            idx = np.random.choice(len(fg_pixels), max_samples, replace=False)
            fg_pixels = fg_pixels[idx]

        return fg_pixels.mean(axis=0).astype(np.float32)
    
    def choose_bg_color(self, fg_mean_rgb):
        diffs = self.CANDIDATE_BACKGROUNDS - fg_mean_rgb[None, :]
        dists = np.sum(diffs ** 2, axis=1)
        return self.CANDIDATE_BACKGROUNDS[np.argmax(dists)].astype(np.uint8)


    def create_visualize(self, sample_id: int, size):
        """
        Create visualization for a sample.
        Paste the binary masks onto the layer images with colors corresponding to instance annotations.
        Also draw bounding boxes on the visualization.
        Creates one visualization per layer.
        """
        # Find all layer images for this sample
        image_files = sorted(self.images_dir.glob(f"{sample_id:06d}_*.png"))
        
        if not image_files:
            return
        
        # Create visualization directory once
        vis_dir = self.output_dir / "visualizations"
        vis_dir.mkdir(exist_ok=True)
        
        # Process each layer
        for image_file in image_files:
            # Extract layer index from filename
            layer_idx = int(image_file.stem.split('_')[-1])
            
            # Load the layer image
            with Image.open(image_file) as img:
                image = img.convert('RGB')
                image = image.resize(size)
                vis_image = np.array(image, dtype=np.float32)  # Use float32 for blending
            
            # Load all masks for this layer
            mask_files = sorted(self.masks_dir.glob(f"{sample_id:06d}_{layer_idx:02d}_*.png"))
            
            if not mask_files:
                continue
            
            # Load bboxes if available
            bboxes = []
            if self.save_bboxes:
                bbox_path = self.bboxes_dir / f"{sample_id:06d}_{layer_idx:02d}.json"
                if bbox_path.exists():
                    with open(bbox_path, 'r') as f:
                        bbox_data = json.load(f)
                        bboxes = bbox_data.get('bboxes', [])
            
            # Generate distinct colors for each instance
            np.random.seed(sample_id * 1000 + layer_idx)  # For reproducibility
            colors = np.random.randint(50, 255, size=(len(mask_files), 3), dtype=np.uint8)
            
            # Overlay each mask with its color (vectorized)
            alpha = 0.8  # Transparency factor
            for i, mask_file in enumerate(mask_files):
                # Load mask
                with Image.open(mask_file) as mask_img:
                    mask_bool = np.array(mask_img) > 0
                
                # Vectorized color overlay (more efficient)
                color = colors[i].astype(np.float32)
                vis_image[mask_bool] = vis_image[mask_bool] * (1 - alpha) + color * alpha
            
            # Convert back to uint8
            vis_image = np.clip(vis_image, 0, 255).astype(np.uint8)
            
            # Draw bounding boxes
            if bboxes:
                vis_image_pil = Image.fromarray(vis_image)
                draw = ImageDraw.Draw(vis_image_pil)
                
                for i, bbox in enumerate(bboxes):
                    if i >= len(colors):
                        break
                    x1, y1, x2, y2 = bbox
                    color_tuple = tuple(colors[i].tolist())
                    # Draw bbox rectangle
                    draw.rectangle([x1, y1, x2, y2], outline=color_tuple, width=2)
                    # Draw instance label with small font
                    label = f"#{i}"
                    try:
                        font = ImageFont.load_default()
                    except:
                        font = None
                    draw.text((x1 + 2, y1 + 2), label, fill=color_tuple, font=font)
                
                vis_image = np.array(vis_image_pil)
            
            # Save visualization
            vis_path = vis_dir / f"{sample_id:06d}_{layer_idx:02d}_vis.png"
            Image.fromarray(vis_image).save(vis_path, quality=95)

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
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=False,
        help="Create visualizations"
    )
    parser.add_argument(
        "--visualization_interval",
        type=int,
        default=10,
        help="Interval for creating visualizations"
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
    converter.convert(visualize=args.visualize, visualization_interval=args.visualization_interval)
    
    print("\n✓ Dataset preparation complete!")

if __name__ == "__main__":
    main()
