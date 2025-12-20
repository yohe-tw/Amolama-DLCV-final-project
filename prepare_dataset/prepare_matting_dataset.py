"""
PicCollage to Image Matting format conversion script.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset
import torchvision.transforms as T
import argparse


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

class PicCollageToImageMatting:
    '''
    Convert PicCollage dataset to Image Matting format
    output folder structure:
    output_dir/
    -- input/
    ---- {file_idx}_{layer_idx}.png
    -- gt/
    ---- {file_idx}_{layer_idx}.png
    -- gt_mask/
    ---- {file_idx}_{layer_idx}.png
    Algorithm:
        Group instances into layers:
        - current_layer = empty image
        - for inst in instances (from back to front):
            if any(current_layer * inst):  # overlap detected
                break  # start new layer
            else:
                current_layer.paste(inst)
        
        For each layer (which may contain multiple instances):
        - Input: background + all previous layers + current layer
        - GT: alpha matte of all instances in current layer (visible parts only, considering occlusions from front)
    '''
    def __init__(self, dataset_name: str, output_dir: str):
        self.dataset_name = dataset_name
        self.output_dir = Path(output_dir)
        self.input_dir = self.output_dir / "input"
        self.gt_dir = self.output_dir / "gt"
        self.gt_mask_dir = self.output_dir / "gt_mask"

    def convert(self):
        """Convert entire dataset"""
        dataset = load_datas(self.dataset_name)
        
        # Create output directories
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.gt_dir.mkdir(parents=True, exist_ok=True)
        self.gt_mask_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nConverting {len(dataset)} samples...")
        for idx, sample in enumerate(tqdm(dataset, desc="Converting samples")):
            try:
                converted_images = self.convert_sample(sample, idx)
                gt_layers, input_images, gt_masks = self.group_instances_into_layers(converted_images)
                self.save_sample(input_images, gt_layers, gt_masks, idx)
            except Exception as e:
                print(f"\n✗ Error processing sample {idx}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\n✓ Conversion complete!")
        print(f"  Input images saved to: {self.input_dir}")
        print(f"  GT alpha mattes saved to: {self.gt_dir}")

    def convert_sample(self, sample: Dict, image_id: int):
        """Convert a single sample to image matting format"""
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
        
        # Get transformation parameters (lists with same length as images)
        top = sample['top']
        left = sample['left']
        width = sample['width']
        height = sample['height']
        angle = sample['angle']
        
        # Ensure all are lists
        if not isinstance(top, list):
            top = [top]
        if not isinstance(left, list):
            left = [left]
        if not isinstance(width, list):
            width = [width]
        if not isinstance(height, list):
            height = [height]
        if not isinstance(angle, list):
            angle = [angle]
        
        # Verify all lists have same length
        n_instances = len(pil_images)
        assert len(top) == n_instances, f"top length {len(top)} != images length {n_instances}"
        assert len(left) == n_instances, f"left length {len(left)} != images length {n_instances}"
        assert len(width) == n_instances, f"width length {len(width)} != images length {n_instances}"
        assert len(height) == n_instances, f"height length {len(height)} != images length {n_instances}"
        assert len(angle) == n_instances, f"angle length {len(angle)} != images length {n_instances}"
        
        # preprocess the images to get everything match the annotated width, height, angle
        converted_images = []
        for i in range(n_instances):
            pil_images[i] = pil_images[i].resize((int(width[i]), int(height[i])))
            converted_images.append(self.full_image_layer(pil_images[i], int(top[i]), int(left[i]), float(angle[i]), canvas_size))
        return converted_images

    def save_sample(self, layers: List[Image.Image], gt_images: List[Image.Image], gt_masks: List[Image.Image], idx: int):
        """Save a sample to the output directory"""
        for i, layer in enumerate(layers):
            layer.save(self.input_dir / f"{idx:06d}_{i:02d}.png")
        for i, gt_image in enumerate(gt_images):
            gt_image.save(self.gt_dir / f"{idx:06d}_{i:02d}.png")
        for i, gt_mask in enumerate(gt_masks):
            gt_mask.save(self.gt_mask_dir / f"{idx:06d}_{i:02d}.png")


    def group_instances_into_layers(self, converted_images: List[Image.Image]) -> List[List[int]]:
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
            images: List of instance images (back to front order)
            top, left, width, height, angle: Transformation parameters for each instance
            canvas_size: (width, height) of the canvas
        
        Returns:
            List of gt layers, List of input images
        """
        input_images = []
        gt_layers = []
        gt_masks = []
        current_layer = Image.new("RGBA", converted_images[0].size, (0, 0, 0, 0))
        current_image = Image.new("RGBA", converted_images[0].size, (0, 0, 0, 0))
        for image in converted_images[::-1]: # process from front to back
            if not np.any(np.array(current_layer) * np.array(image)): # if no overlap, add to current layer
                current_layer = Image.alpha_composite(current_layer, image)
            else:
                gt_layers.append(current_layer.copy())
                mask = current_layer.copy().getchannel("A")
                mask = mask.point(lambda x: 0 if x == 0 else 255, 'L') # quantize to 0 or 255
                gt_masks.append(mask)
                current_layer = Image.new("RGBA", converted_images[0].size, (0, 0, 0, 0))
                current_layer = Image.alpha_composite(current_layer, image)

        gt_layers.append(current_layer.copy())
        mask = current_layer.copy().getchannel("A")
        mask = mask.point(lambda x: 0 if x == 0 else 255, 'L') # quantize to 0 or 255
        gt_masks.append(mask)
        
        for layer in gt_layers[::-1]:
            # create gt images by stacking the layers from back to front
            current_image = Image.alpha_composite(current_image, layer)
            input_images.append(current_image.copy())
        input_images = input_images[::-1] # reverse the list to get the correct order
        return gt_layers, input_images, gt_masks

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


def main():
    """Main entry point"""
    
    parser = argparse.ArgumentParser(
        description="Convert PicCollage dataset to Image Matting format"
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
        default="./matting_dataset",
        help="Output directory for converted dataset"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("PicCollage to Image Matting Format Converter")
    print("=" * 60)
    print()
    
    # Convert dataset
    converter = PicCollageToImageMatting(
        dataset_name=args.dataset,
        output_dir=args.output_dir
    )
    converter.convert()
    
    print("\n✓ Dataset preparation complete!")

if __name__ == "__main__":
    main()