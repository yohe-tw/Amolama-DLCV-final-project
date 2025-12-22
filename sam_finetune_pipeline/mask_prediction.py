"""
Mask Prediction Script for Inpainting Pipeline

This script:
1. Loads finetuned SAM2 and amodal SAM2 models
2. Runs inference on images with bounding boxes
3. Quantizes outputs (0.3 threshold for amodal, 0.5 for normal SAM2)
4. Calculates inpainting mask = max(amodal_mask - sam_mask, 0)
5. Saves original image, bbox info, and inpainting mask
"""

import os
import shutil
import torch, torchvision
import numpy as np
import argparse
import glob
from transformers import Sam2Processor, Sam2Model
from PIL import Image
import json
from tqdm import tqdm
from scipy import ndimage
import cv2
import numpy as np
from scipy import ndimage
from advance_refine import clean_sam_text_segmentation


def load_model(device, checkpoint_path=None):
    """Load SAM2 model with optional checkpoint"""
    pretrained_model = 'facebook/sam2.1-hiera-base-plus'
    
    model = Sam2Model.from_pretrained(pretrained_model).to(device)
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}...")
        state_dict = torch.load(checkpoint_path, map_location=device)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys: {unexpected_keys}")
    model.eval()
    processor = Sam2Processor.from_pretrained(pretrained_model)
    
    return model, processor


def quantize_mask(mask, threshold=0.5):
    """
    Quantize mask: values > threshold -> 1, else -> 0
    
    Args:
        mask: numpy array of mask values (0-1 range)
        threshold: quantization threshold
    
    Returns:
        Quantized binary mask (0 or 1)
    """
    return (mask > threshold).astype(np.float32)


def calculate_inpainting_mask(amodal_mask, sam_mask):
    """
    Calculate inpainting mask: max(amodal_mask - sam_mask, 0)
    
    Args:
        amodal_mask: quantized amodal mask (0 or 1)
        sam_mask: quantized SAM2 mask (0 or 1)
    
    Returns:
        Inpainting mask (0 or 1)
    """
    diff = amodal_mask - sam_mask
    inpainting_mask = np.maximum(diff, 0)
    return inpainting_mask


def get_image_files(image_dir):
    """Get all image files from the images directory."""
    image_extensions = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(image_dir, f'*{ext}')))
    return sorted(image_files)


def bbox_yolo_to_sam_format(bbox_yolo, img_width, img_height):
    """
    Convert YOLO format bbox (normalized center) to SAM format (pixel coordinates [x1, y1, x2, y2])
    
    Args:
        bbox_yolo: dict with 'bbox' containing x_center, y_center, width, height (normalized)
        img_width: image width in pixels
        img_height: image height in pixels
    
    Returns:
        List [x1, y1, x2, y2] in pixel coordinates
    """
    x_center = bbox_yolo['bbox']['x_center']
    y_center = bbox_yolo['bbox']['y_center']
    width = bbox_yolo['bbox']['width']
    height = bbox_yolo['bbox']['height']
    
    # Convert to pixel coordinates
    x_center_px = x_center * img_width
    y_center_px = y_center * img_height
    width_px = width * img_width
    height_px = height * img_height
    
    # Convert to [x1, y1, x2, y2]
    x1 = x_center_px - width_px / 2
    y1 = y_center_px - height_px / 2
    x2 = x_center_px + width_px / 2
    y2 = y_center_px + height_px / 2
    
    return [x1, y1, x2, y2]

def dilate_and_smooth_mask(
    mask,
    dilate_radius=3,
    close_radius=5,
    blur_radius=7,
):
    """
    mask: float or binary mask in [0,1]
    """
    mask_u8 = (mask > 0.5).astype(np.uint8) * 255

    if close_radius > 0:
        kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_radius, close_radius)
        )
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel_close)

    if dilate_radius > 0:
        kernel_dilate = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_radius, dilate_radius)
        )
        mask_u8 = cv2.dilate(mask_u8, kernel_dilate, iterations=1)

    if blur_radius > 0:
        mask_u8 = cv2.GaussianBlur(mask_u8, (blur_radius, blur_radius), 0)
        _, mask_u8 = cv2.threshold(mask_u8, 127, 255, cv2.THRESH_BINARY)

    return (mask_u8 > 0).astype(np.float32)

def process_single_image(
    sam_model, sam_processor,
    amodal_model, amodal_processor,
    device,
    image_path,
    bbox_dir,
    output_dir,
    lama_output_dir,
    file_id,
    amodal_threshold=0.3,
    sam_threshold=0.5,
    use_gaussian_blur=False,
    refine_times=0, # default: 0, means no refinement
    fragment_threshold=0.02,
    background_threshold=0.97,
    dilation_radius=8,
    closing_radius=16,
    blur_radius=0,
):
    """
    Process a single image: run both SAM2 and amodal SAM2, calculate inpainting mask
    
    Args:
        sam_model: Finetuned SAM2 model
        sam_processor: SAM2 processor
        amodal_model: Amodal SAM2 model
        amodal_processor: Amodal SAM2 processor
        device: Device to run on
        image_path: Path to input image
        bbox_dir: Directory containing bbox JSON files
        output_dir: Output directory
        lama_output_dir: Output directory for LaMa inpainting input format
        file_id: File identifier (basename without extension)
        amodal_threshold: Quantization threshold for amodal mask (default: 0.3)
        sam_threshold: Quantization threshold for SAM2 mask (default: 0.5)
        use_gaussian_blur: Whether to use gaussian blur to refine the masks (default: False). If True, the gaussian blur kernel size is 3x3.
        refine_times: Number of times to refine the masks by the refine_masks function (default: 0).
        fragment_threshold: Threshold for filtering small inpainting masks (default: 0.02).
        background_threshold: Threshold for detecting background masks (default: 0.97).
        dilation_radius: Dilation radius for the inpainting masks (default: 8).
        closing_radius: Closing radius for the inpainting masks (default: 16).
        blur_radius: Blur radius for the inpainting masks (default: 0).
    """
    # Create output directory for this file
    file_output_dir = os.path.join(output_dir, file_id)
    os.makedirs(file_output_dir, exist_ok=True)
    
    # Load image
    image = Image.open(image_path).convert("RGB")
    image_basename = os.path.splitext(os.path.basename(image_path))[0]
    image_size = image.size
    img_width, img_height = image_size
    
    # Save original image
    original_image_path = os.path.join(file_output_dir, 'original_image.png')
    image.save(original_image_path)

    # Save the LaMa inpainting input format
    lama_image_path = os.path.join(lama_output_dir, f'{image_basename}.png')
    image.save(lama_image_path)
    print(f"Processing: {image_basename}")
    
    # Load bboxes
    bbox_filename = image_basename + '.json'
    bbox_path = os.path.join(bbox_dir, bbox_filename) if bbox_dir else None
    
    if not bbox_path or not os.path.exists(bbox_path):
        print(f"  Warning: Bbox file not found: {bbox_path}, skipping")
        return
    
    with open(bbox_path, 'r') as f:
        bbox_data = json.load(f)
    
    # Get bboxes list - convert from YOLO format to SAM format if needed
    bboxes_list = []
    raw_entries = []
    if 'bboxes' in bbox_data:
        # YOLO format bboxes
        for bbox_yolo in bbox_data['bboxes']:
            if 'bbox_pixels' in bbox_yolo:
                # Already in pixel format - use this
                bbox_pixels = bbox_yolo['bbox_pixels']
                bboxes_list.append([bbox_pixels['x1'], bbox_pixels['y1'], 
                                   bbox_pixels['x2'], bbox_pixels['y2']])
                raw_entries.append(bbox_yolo)
            elif 'bbox' in bbox_yolo:
                # Convert from YOLO normalized format
                bbox_sam = bbox_yolo_to_sam_format(bbox_yolo, img_width, img_height)
                bboxes_list.append(bbox_sam)
                raw_entries.append(bbox_yolo)
    elif 'detections' in bbox_data:
        # Alternative format with detections
        for detection in bbox_data['detections']:
            if 'bbox_pixels' in detection:
                bbox_pixels = detection['bbox_pixels']
                bboxes_list.append([bbox_pixels['x1'], bbox_pixels['y1'], 
                                   bbox_pixels['x2'], bbox_pixels['y2']])
            elif 'bbox' in detection:
                bbox_sam = bbox_yolo_to_sam_format(detection, img_width, img_height)
                bboxes_list.append(bbox_sam)
    else:
        # Direct list format (already in [x1, y1, x2, y2] format)
        bboxes_list = bbox_data.get('bboxes', [])
    
    if len(bboxes_list) == 0:
        print(f"  Warning: No bboxes found for {image_basename}, skipping")
        return
    
    # Save bbox information
    bbox_info_path = os.path.join(file_output_dir, 'bbox_info.json')
    with open(bbox_info_path, 'w') as f:
        json.dump(bbox_data, f, indent=2)
    
    # Prepare inputs for inference
    sam_inputs = sam_processor(images=image, input_boxes=[bboxes_list], return_tensors="pt").to(device)
    amodal_inputs = amodal_processor(images=image, input_boxes=[bboxes_list], return_tensors="pt").to(device)
    
    # Run both models
    with torch.no_grad():
        # SAM2 inference
        sam_output = sam_model(**sam_inputs)
        sam_pred_masks = sam_output.pred_masks.cpu()
        sam_iou_scores = sam_output.iou_scores.cpu()
        
        # Amodal SAM2 inference
        amodal_output = amodal_model(**amodal_inputs)
        amodal_pred_masks = amodal_output.pred_masks.cpu()
        amodal_iou_scores = amodal_output.iou_scores.cpu()

    # Collect all masks into lists
    sam_masks_list = []
    amodal_masks_list = []
    inpainting_masks_list = []
    
    for i in range(len(bboxes_list)):
        # Get the mask with the highest iou score for SAM2
        sam_max_iou_index = sam_iou_scores[0][i].argmax()
        sam_mask_logits = sam_pred_masks[0][i][sam_max_iou_index]  # Still on CPU from earlier
        sam_mask_raw = torch.sigmoid(sam_mask_logits).numpy()  # Convert logits to probabilities
        
        # Get the mask with the highest iou score for Amodal SAM2
        amodal_max_iou_index = amodal_iou_scores[0][i].argmax()
        amodal_mask_logits = amodal_pred_masks[0][i][amodal_max_iou_index]  # Still on CPU from earlier
        amodal_mask_raw = torch.sigmoid(amodal_mask_logits).numpy()  # Convert logits to probabilities
        
        # Resize masks to image size
        sam_mask_resized = Image.fromarray(sam_mask_raw).resize((img_width, img_height), Image.Resampling.BILINEAR)
        amodal_mask_resized = Image.fromarray(amodal_mask_raw).resize((img_width, img_height), Image.Resampling.BILINEAR)
        # Gaussian blur the masks
        if use_gaussian_blur:
            sam_mask_resized = torchvision.transforms.functional.gaussian_blur(sam_mask_resized, kernel_size=(3, 3), sigma=(1.0, 1.0))
            amodal_mask_resized = torchvision.transforms.functional.gaussian_blur(amodal_mask_resized, kernel_size=(3, 3), sigma=(1.0, 1.0))
        sam_mask_resized = np.array(sam_mask_resized)
        amodal_mask_resized = np.array(amodal_mask_resized)
        
        # Quantize masks
        sam_mask_quantized = quantize_mask(sam_mask_resized, threshold=sam_threshold)
        amodal_mask_quantized = quantize_mask(amodal_mask_resized, threshold=amodal_threshold)
        
        # Calculate inpainting mask
        inpainting_mask = calculate_inpainting_mask(amodal_mask_quantized, sam_mask_quantized)

        # Add to lists
        sam_masks_list.append(sam_mask_quantized)
        amodal_masks_list.append(amodal_mask_quantized)
        inpainting_masks_list.append(inpainting_mask)
    
    # Apply refinement if requested
    deleted_mask_indices = []
    background_added = False
    # refine for iter times
    for i in range(refine_times):
        print(f"  Applying mask refinement {i+1}/{refine_times} times: {len(sam_masks_list)} masks before refinement")
        refined_sam_masks, refined_amodal_masks, refined_inpainting_masks, refined_bboxes, deleted_mask_indices, background_added = refine_masks(
            sam_masks_list, amodal_masks_list, inpainting_masks_list, bboxes_list, image, raw_entries,
            fragment_threshold=fragment_threshold, background_threshold=background_threshold
        )
        # Update lists with refined versions
        sam_masks_list = refined_sam_masks
        amodal_masks_list = refined_amodal_masks
        inpainting_masks_list = refined_inpainting_masks
        bboxes_list = refined_bboxes
        print(f"  Applied mask refinement: {len(sam_masks_list)} masks after refinement (deleted {len(deleted_mask_indices)}, background added: {background_added})")

    # Save all masks (either original or refined)
    for i in range(len(sam_masks_list)):
        # SAM2 mask
        sam_mask_path = os.path.join(file_output_dir, f'{i}_sam_mask.png')
        Image.fromarray((sam_masks_list[i] * 255).astype(np.uint8)).save(sam_mask_path)
        
        # Amodal mask
        amodal_mask_path = os.path.join(file_output_dir, f'{i}_amodal_mask.png')
        Image.fromarray((amodal_masks_list[i] * 255).astype(np.uint8)).save(amodal_mask_path)
        
        # Inpainting mask
        inpainting_mask_path = os.path.join(file_output_dir, f'{i}_inpainting_mask.png')
        Image.fromarray((inpainting_masks_list[i] * 255).astype(np.uint8)).save(inpainting_mask_path)
        
        # Save as the LaMa inpainting input format
        inpaintint_mask_lama_path = os.path.join(lama_output_dir, f'{image_basename}_mask{i:03d}.png')
        Image.fromarray((inpainting_masks_list[i] * 255).astype(np.uint8)).save(inpaintint_mask_lama_path)

        # print(f"  Saved masks for bbox {i}: SAM2, Amodal, Inpainting")

    if refine_times > 0:
        # Get the original bbox entries
        original_bbox_entries = []
        if 'bboxes' in bbox_data:
            original_bbox_entries = bbox_data['bboxes']
        elif 'detections' in bbox_data:
            original_bbox_entries = bbox_data['detections']
        
        # Build the updated bbox entries list
        updated_bbox_entries = []
        
        # Add original entries for masks that weren't deleted (preserve all original data)
        for orig_idx in range(len(original_bbox_entries)):
            if orig_idx not in deleted_mask_indices:
                updated_bbox_entries.append(original_bbox_entries[orig_idx])
        
        # Add new background mask entry if it was added
        if background_added:
            background_entry = {
                "class_id": 2,
                "class_name": "ImageElement",
                "confidence": 1.0,
                "bbox": {
                    "x_center": 0.5,
                    "y_center": 0.5,
                    "width": 1.0,
                    "height": 1.0
                },
                "bbox_pixels": {
                    "x1": 0,
                    "y1": 0,
                    "x2": img_width,
                    "y2": img_height
                }
            }
            updated_bbox_entries.append(background_entry)
        
        # Update the bbox_data structure
        if 'bboxes' in bbox_data:
            bbox_data['bboxes'] = updated_bbox_entries
            if 'num_detections' in bbox_data:
                bbox_data['num_detections'] = len(updated_bbox_entries)
        elif 'detections' in bbox_data:
            bbox_data['detections'] = updated_bbox_entries
            if 'num_detections' in bbox_data:
                bbox_data['num_detections'] = len(updated_bbox_entries)
        else:
            # Direct list format - just update the list
            bbox_data['bboxes'] = bboxes_list
        
        # Save updated bbox data to the original file
        with open(bbox_path, 'w') as f:
            json.dump(bbox_data, f, indent=2)
        print(f"  Updated original bbox file with refined bboxes (kept {len(updated_bbox_entries) - (1 if background_added else 0)} original, deleted {len(deleted_mask_indices)}, added {1 if background_added else 0} background)")
    
    print(f"  ✓ Completed processing {image_basename}")


def refine_masks(sam_masks, amodal_masks, inpainting_masks, bboxes, original_img_np, raw_entries, fragment_threshold=0.02, background_threshold=0.97, dilation_radius=8, closing_radius=16, blur_radius=0):
    """
    Three main heuristics:
    1. If the inpainting mask is very small compare to the bbox area, they are likely noise, we should not use it.
    2. If there are amodal masks that has area / (image size) > background_threshold, they are likely background, directly replace with full mask, and treat as background, if no, add a background layer mask manually.
    3. If there are pixels that are not in all sam_masks, try to group them into some masks by the following algorithm:
        - Find connected components in the pixels that are not in all sam_masks.
        - For each connected component, consider all bboxes region, if the connected component has highest inpainting_mask-unused_pixels iou, add them to the corresponding sam_mask, remove from inpainting_mask.
    4. Light dilation and smooth the amodal masks, so that front objects are covered more completely.
    Input:
        sam_masks: list of sam masks
        amodal_masks: list of amodal masks
        inpainting_masks: list of inpainting masks
        bboxes: list of bboxes
        fragment_threshold: threshold for filtering small inpainting masks
        background_threshold: threshold for detecting background masks
        dilation_radius: Dilation radius for the inpainting masks (default: 8).
        closing_radius: Closing radius for the inpainting masks (default: 16).
        blur_radius: Blur radius for the inpainting masks (default: 0).
    Output:
        refined_sam_masks: list of refined sam masks, same shape as sam_masks
        refined_amodal_masks: list of refined amodal masks, same shape as amodal_masks
        refined_inpainting_masks: list of refined inpainting masks, same shape as inpainting_masks
        refined_bboxes: list of refined bboxes matching the refined masks
        deleted_mask_indices: list of indices of masks that were deleted
        background_added: boolean indicating if a background mask was added
    """
    image_area = sam_masks[0].shape[0] * sam_masks[0].shape[1]
    # Make copies to avoid modifying input arrays
    refined_sam_masks = [mask.copy() for mask in sam_masks]
    refined_amodal_masks = [mask.copy() for mask in amodal_masks]
    refined_inpainting_masks = [mask.copy() for mask in inpainting_masks]
    refined_bboxes = [bbox.copy() if isinstance(bbox, (list, np.ndarray)) else bbox[:] for bbox in bboxes]
    
    # Calculate union of all sam_masks to find pixels not covered by any mask
    union_of_sam_masks = np.zeros_like(sam_masks[0])
    for sam_mask in refined_sam_masks:
        union_of_sam_masks = np.maximum(union_of_sam_masks, sam_mask)
    
    remaining_pixels = 1.0 - union_of_sam_masks  # Pixels not in any sam_mask
    background_finded = False
    background_idx = None
    mask_to_remove = [] # only for redundant background masks
    
    for i in range(len(refined_inpainting_masks)):
        # first heuristic: filter small inpainting masks (replace with zero mask)
        bbox_area = (refined_bboxes[i][2] - refined_bboxes[i][0]) * (refined_bboxes[i][3] - refined_bboxes[i][1])
        if bbox_area > 0 and refined_inpainting_masks[i].sum() / bbox_area < fragment_threshold:
            refined_inpainting_masks[i] = np.zeros_like(refined_inpainting_masks[i])
            refined_amodal_masks[i] = refined_sam_masks[i].copy()
        
        # second heuristic: filter background masks
        if bbox_area > 0 and amodal_masks[i].sum() / image_area > background_threshold:
            if background_finded:   # directly remove the mask
                mask_to_remove.append(i)
            else:
                background_finded = True
                background_idx = i
                refined_amodal_masks[i] = np.ones_like(refined_amodal_masks[i]) # set to full mask
                refined_inpainting_masks[i] = calculate_inpainting_mask(refined_amodal_masks[i], refined_sam_masks[i])  # recalculate the inpainting mask
    # print(len(refined_sam_masks), len(raw_entries))
    # Remove redundant background masks (in reverse order to maintain indices)
    # Additional note: If the yolo iou is set lower than 0.9, there shouldn't exist redundant background masks.
    for idx in sorted(mask_to_remove, reverse=True):
        refined_sam_masks.pop(idx)
        refined_amodal_masks.pop(idx)
        refined_inpainting_masks.pop(idx)
        refined_bboxes.pop(idx)
        raw_entries.pop(idx)
    
    # Track if background mask was added
    background_added = False
    # If no background mask found, add manually, directly use remaining pixels as sam_mask, set amodal_mask to full mask, and inpainting_mask to amodal_mask - sam_mask.
    if not background_finded:
        refined_sam_masks.append(remaining_pixels)
        refined_amodal_masks.append(np.ones_like(remaining_pixels))
        refined_inpainting_masks.append(calculate_inpainting_mask(refined_amodal_masks[-1], refined_sam_masks[-1]))
        # Add full image bbox for the background mask
        h, w = remaining_pixels.shape
        refined_bboxes.append([0.0, 0.0, float(w), float(h)])
        background_added = True
        background_idx = len(refined_sam_masks) - 1
    
    # Update remaining_pixels after mask removal
    if len(refined_sam_masks) > 0:
        union_of_sam_masks = np.zeros_like(refined_sam_masks[0])
        for sam_mask in refined_sam_masks:
            union_of_sam_masks = np.maximum(union_of_sam_masks, sam_mask)
        remaining_pixels = 1.0 - union_of_sam_masks
    
    # third heuristic: find pixels that are not in any sam_masks, try to group them into some masks
    if remaining_pixels.sum() > 0 and len(refined_sam_masks) > 0:
        # Find connected components in the remaining pixels
        remaining_pixels_binary = (remaining_pixels > 0.5).astype(np.uint8)
        labeled_components, num_components = ndimage.label(remaining_pixels_binary)
        
        # For each connected component, find the best matching bbox
        for component_id in range(1, num_components + 1):
            component_mask = (labeled_components == component_id).astype(np.float32)
            component_area = component_mask.sum()
            
            if component_area == 0:
                continue
            
            best_iou = -1
            best_mask_idx = -1
            
            # Calculate IoU between component and each bbox region's unused inpainting pixels
            for mask_idx in range(len(refined_sam_masks)):
                # Get bbox region
                x1, y1, x2, y2 = refined_bboxes[mask_idx]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Clip to image bounds
                h, w = component_mask.shape
                x1 = max(0, min(x1, w))
                y1 = max(0, min(y1, h))
                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))
                
                if x2 <= x1 or y2 <= y1:
                    continue

                # Get unused pixels in inpainting mask within bbox region
                bbox_inpainting_unused = refined_inpainting_masks[mask_idx][y1:y2, x1:x2].copy()
                bbox_component = component_mask[y1:y2, x1:x2]
                
                # Calculate IoU: intersection / union
                intersection = (bbox_component * bbox_inpainting_unused).sum()
                union = bbox_component.sum() + bbox_inpainting_unused.sum() - intersection
                
                if union > 0:
                    iou = intersection / union
                    if iou > best_iou:
                        best_iou = iou
                        best_mask_idx = mask_idx
            
            # If we found a good match (IoU > 0), add component to the corresponding sam_mask
            if best_mask_idx >= 0 and best_iou > 0:
                # Add component to sam_mask
                # print(f"Adding component {component_id} to sam_mask {best_mask_idx} with iou {best_iou}")   # for debugging
                refined_sam_masks[best_mask_idx] = np.maximum(refined_sam_masks[best_mask_idx], component_mask)
                # Remove component from inpainting_mask to avoid unnecessary inpainting
                refined_inpainting_masks[best_mask_idx] = np.maximum(
                    0, refined_inpainting_masks[best_mask_idx] - component_mask
                )
                # Update amodal_mask if needed (component should be part of amodal)
                refined_amodal_masks[best_mask_idx] = np.maximum(refined_amodal_masks[best_mask_idx], component_mask)
    
    # fourth heuristic: light dilation and smooth the inpainting masks
    for i in range(len(refined_inpainting_masks)):
        if i < len(raw_entries) and raw_entries[i]['class_id'] == 1 and np.sum(refined_inpainting_masks[i]) == 0: # text
            # cv2.imwrite('before_refine.png', ((refined_amodal_masks[i])*255).astype(np.uint8))
            new_refined_amodal_masks = dilate_and_smooth_mask(refined_amodal_masks[i], dilate_radius=dilation_radius, close_radius=closing_radius, blur_radius=blur_radius)
            # cv2.imwrite('after_refine.png', (new_refined_amodal_masks*255).astype(np.uint8))
            # input()
            # print(refined_sam_masks[i], refined_amodal_masks[i]
            # cv2.imwrite('test1.png', refined_amodal_masks[i])
            refined_amodal_masks[i] = new_refined_amodal_masks
            # input()
            refined_sam_masks[i] = refined_amodal_masks[i]
    
    for i in range(len(refined_inpainting_masks)):
        if background_idx is not None and i == background_idx:
            new_inpainting_mask = dilate_and_smooth_mask(refined_inpainting_masks[i], dilate_radius=dilation_radius * 4, close_radius=closing_radius * 4, blur_radius=blur_radius * 4)
        else:
            new_inpainting_mask = dilate_and_smooth_mask(refined_inpainting_masks[i], dilate_radius=dilation_radius, close_radius=closing_radius, blur_radius=blur_radius)
        newly_added_pixels = np.bitwise_xor(new_inpainting_mask.astype(bool), refined_inpainting_masks[i].astype(bool)) # xor operation between new_inpainting_mask and refined_inpainting_masks[i]
        refined_inpainting_masks[i] = new_inpainting_mask
        # Update sam_masks and amodal_masks
        refined_sam_masks[i] = np.maximum(0, refined_sam_masks[i] - newly_added_pixels.astype(np.uint8))
        refined_amodal_masks[i] = np.maximum(refined_amodal_masks[i], newly_added_pixels.astype(np.uint8))
    # print(len(refined_inpainting_masks), len(raw_entries))
    
    for i in range(len(refined_inpainting_masks)):
        if i < len(raw_entries) and raw_entries[i]['class_id'] == 1: # text
            new_refined_amodal_masks = clean_sam_text_segmentation(refined_amodal_masks[i], original_img_np)
            # print(refined_sam_masks[i], refined_amodal_masks[i]
            # cv2.imwrite('test1.png', refined_amodal_masks[i])
            refined_amodal_masks[i] = new_refined_amodal_masks / 255
            # input()
            refined_sam_masks[i] = refined_sam_masks[i] * refined_amodal_masks[i] # and
            refined_inpainting_masks[i] = calculate_inpainting_mask(refined_amodal_masks[i], refined_sam_masks[i])
    
    return refined_sam_masks, refined_amodal_masks, refined_inpainting_masks, refined_bboxes, mask_to_remove, background_added

def main():
    parser = argparse.ArgumentParser(
        description='Mask prediction for inpainting pipeline: SAM2 and Amodal SAM2'
    )
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Input directory containing images')
    parser.add_argument('--bbox_dir', type=str, required=True,
                        help='Directory containing bbox JSON files')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory to store results')
    parser.add_argument('--lama_output_dir', type=str, required=True,
                        help='Output directory to store LaMa inpainting input format')
    parser.add_argument('--sam_checkpoint', type=str, default=None,
                        help='Path to finetuned SAM2 checkpoint (optional)')
    parser.add_argument('--amodal_checkpoint', type=str, default=None,
                        help='Path to amodal SAM2 checkpoint (optional)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu). Default: auto-detect')
    parser.add_argument('--amodal_threshold', type=float, default=0.3,
                        help='Quantization threshold for amodal mask (default: 0.3)')
    parser.add_argument('--sam_threshold', type=float, default=0.5,
                        help='Quantization threshold for SAM2 mask (default: 0.5)')
    parser.add_argument('--refine_times', type=int, default=0,
                        help='Number of times to refine the masks by the refine_masks function (default: 0)')
    parser.add_argument('--fragment_threshold', type=float, default=0.02,
                        help='Threshold for filtering small inpainting masks (default: 0.02)')
    parser.add_argument('--background_threshold', type=float, default=0.97,
                        help='Threshold for detecting background masks (default: 0.97)')
    parser.add_argument('--use_gaussian_blur', action='store_true', default=False,
                        help='Whether to use gaussian blur to refine the masks (default: False)')
    parser.add_argument('--dilation_radius', type=int, default=8,
                        help='Dilation radius for the inpainting masks (default: 8)')
    parser.add_argument('--closing_radius', type=int, default=16,
                        help='Closing radius for the inpainting masks (default: 16)')
    parser.add_argument('--blur_radius', type=int, default=0,
                        help='Blur radius for the inpainting masks (default: 0)')
    args = parser.parse_args()

    # clear the output directory
    if os.path.exists(args.output_dir):
        shutil.rmtree(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Validate directories
    if not os.path.exists(args.input_dir):
        raise ValueError(f"Input directory not found: {args.input_dir}")
    if not os.path.exists(args.bbox_dir):
        raise ValueError(f"Bbox directory not found: {args.bbox_dir}")
    
    # Get all image files
    image_files = get_image_files(args.input_dir)
    if len(image_files) == 0:
        raise ValueError(f"No image files found in {args.input_dir}")
    
    print(f"Found {len(image_files)} image files")
    
    # Load models
    print("Loading SAM2 model...")
    sam_model, sam_processor = load_model(device, checkpoint_path=args.sam_checkpoint)
    print("SAM2 model loaded successfully")
    
    print("Loading Amodal SAM2 model...")
    amodal_model, amodal_processor = load_model(device, checkpoint_path=args.amodal_checkpoint)
    print("Amodal SAM2 model loaded successfully")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.lama_output_dir, exist_ok=True)

    # Process each image
    for image_path in tqdm(image_files, desc="Processing images"):
        file_id = os.path.splitext(os.path.basename(image_path))[0]
        try:
            process_single_image(
                sam_model, sam_processor,
                amodal_model, amodal_processor,
                device,
                image_path,
                args.bbox_dir,
                args.output_dir,
                args.lama_output_dir,
                file_id,
                amodal_threshold=args.amodal_threshold,
                sam_threshold=args.sam_threshold,
                refine_times=args.refine_times,
                use_gaussian_blur=args.use_gaussian_blur,
                fragment_threshold=args.fragment_threshold,
                background_threshold=args.background_threshold,
                dilation_radius=args.dilation_radius,
                closing_radius=args.closing_radius,
                blur_radius=args.blur_radius
            )
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n✓ Inference complete! Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

