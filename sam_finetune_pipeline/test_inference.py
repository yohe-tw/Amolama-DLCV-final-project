import os
import torch
import numpy as np
import argparse
import random
import glob
from transformers import Sam2Processor, Sam2Model
from PIL import Image
import json

def load_model(device, checkpoint_path=None):
    pretrained_model = 'facebook/sam2.1-hiera-base-plus'
    
    model = Sam2Model.from_pretrained(pretrained_model).to(device)
    if checkpoint_path is not None:
        state_dict = torch.load(checkpoint_path, map_location=device)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys: {unexpected_keys}")
    model.eval()
    processor = Sam2Processor.from_pretrained(pretrained_model)

    return model, processor

def get_image_files(image_dir):
    """Get all image files from the images directory."""
    image_extensions = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(image_dir, f'*{ext}')))
    return sorted(image_files)

def process_single_image(model, processor, device, image_path, bbox_dir, mask_dir, output_dir, file_id):
    """Process a single image: load, inference, and save results."""
    # Create output subfolder for this file
    file_output_dir = os.path.join(output_dir, file_id)
    pred_dir = os.path.join(file_output_dir, 'prediction')
    gt_dir = os.path.join(file_output_dir, 'gt')
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    
    # Load image
    image = Image.open(image_path).convert("RGB")
    image_basename = os.path.splitext(os.path.basename(image_path))[0]
    image_size = image.size

    # Save input image
    input_path = os.path.join(file_output_dir, 'input.png')
    image.save(input_path)
    print(f"Processing: {image_basename}")
    
    # Load bboxes
    bbox_filename = image_basename + '.json'
    bbox_path = os.path.join(bbox_dir, bbox_filename) if bbox_dir else None
    bboxes_list = []
    if bbox_path and os.path.exists(bbox_path):
        with open(bbox_path, 'r') as f:
            bbox_data = json.load(f)
        bboxes_list = bbox_data.get('bboxes', [])
    else:
        print(f"  Warning: Bbox file not found: {bbox_path}")
    
    if len(bboxes_list) == 0:
        print(f"  Warning: No bboxes found for {image_basename}, skipping inference")
        return
    
    # Load ground truth masks
    if mask_dir:
        gt_mask_pattern = os.path.join(mask_dir, f'{image_basename}_*.*')
        gt_mask_files = sorted(glob.glob(gt_mask_pattern))
        for idx, gt_mask_file in enumerate(gt_mask_files):
            gt_mask = Image.open(gt_mask_file).convert("L")
            gt_mask = gt_mask.resize((image_size[0], image_size[1]), Image.Resampling.NEAREST)
            gt_output_path = os.path.join(gt_dir, f'{idx}_mask.png')
            gt_mask.save(gt_output_path)
            print(f"  Saved GT mask: {gt_output_path}")
    
    # Prepare inputs for inference
    inputs = processor(images=image, input_boxes=[bboxes_list], return_tensors="pt").to(device)
    
    # Run model
    with torch.no_grad():
        output = model(**inputs)
        pred_masks = output.pred_masks.cpu()
        iou_scores = output.iou_scores.cpu()
    
    # Post-process the masks
    masks_np = []
    for i in range(len(bboxes_list)):
        # get the mask with the highest iou score
        max_iou_index = iou_scores[0][i].argmax()
        mask = pred_masks[0][i][max_iou_index]
        masks_np.append(mask.detach().cpu().numpy())
    
    # Save predicted masks
    for i in range(len(masks_np)):
        # binary mask (0 or 1) to 0 or 255, and then store as uint8
        image_data = (masks_np[i].astype(np.uint8) * 255)
        pred_output_path = os.path.join(pred_dir, f'{i}_mask.png')
        Image.fromarray(image_data).resize((image_size[0], image_size[1]), Image.Resampling.NEAREST).save(pred_output_path)
        print(f"  Saved prediction: {pred_output_path}")

def main():
    parser = argparse.ArgumentParser(description='Test inference on SAM2 model with random file selection')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Input directory containing subfolders: images, bboxes, and masks (or gt_masks)')
    parser.add_argument('--num_files', type=int, required=True,
                        help='Number of files to randomly select and process')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint (optional)')
    parser.add_argument('--output_dir', type=str, default='inference_results',
                        help='Output directory to store results (default: inference_results)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu). Default: auto-detect')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed if provided
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    
    # Setup device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Setup paths
    image_dir = os.path.join(args.input_dir, 'images')
    bbox_dir = os.path.join(args.input_dir, 'bboxes')
    # Try both 'masks' and 'gt_masks' as folder names
    mask_dir = None
    for mask_folder_name in ['masks', 'gt_masks', 'gt']:
        potential_mask_dir = os.path.join(args.input_dir, mask_folder_name)
        if os.path.exists(potential_mask_dir):
            mask_dir = potential_mask_dir
            break
    
    # Validate directories
    if not os.path.exists(image_dir):
        raise ValueError(f"Images directory not found: {image_dir}")
    if not os.path.exists(bbox_dir):
        print(f"Warning: Bbox directory not found: {bbox_dir}")
        bbox_dir = None
    if mask_dir is None:
        print(f"Warning: Mask directory not found in {args.input_dir} (tried: masks, gt_masks, gt)")
    
    # Get all image files
    image_files = get_image_files(image_dir)
    if len(image_files) == 0:
        raise ValueError(f"No image files found in {image_dir}")
    
    print(f"Found {len(image_files)} image files")
    
    # Randomly select files
    num_files_to_select = min(args.num_files, len(image_files))
    selected_files = random.sample(image_files, num_files_to_select)
    print(f"Randomly selected {num_files_to_select} files for processing")
    
    # Load model
    print(f"Loading model...")
    model, processor = load_model(device, checkpoint_path=args.checkpoint)
    print("Model loaded successfully")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process each selected file
    for image_path in selected_files:
        file_id = os.path.splitext(os.path.basename(image_path))[0]
        try:
            process_single_image(model, processor, device, image_path, bbox_dir, mask_dir, 
                               args.output_dir, file_id)
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue
    
    print(f"\nInference complete! Results saved to: {args.output_dir}")

if __name__ == "__main__":
    main()