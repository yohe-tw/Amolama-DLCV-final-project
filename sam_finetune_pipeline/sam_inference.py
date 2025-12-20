# this file is for inference sam with layerD output
import os
import torch
import numpy as np
import argparse
import random
import glob
from transformers import Sam2Processor, Sam2Model
from PIL import Image
import json
from tqdm import tqdm
from utils.bbox import sort_bboxes_by_area, filter_bboxes_by_overlap, area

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

def read_bbox_file(bbox_path, filter_threshold=0.95):
    
    with open(bbox_path, 'r') as f:
        bboxes = json.load(f)
    if not 'bboxes' in bboxes:
        raise ValueError(f"No 'bboxes' key found in {bbox_path}")
    # convert to list of [x1, y1, x2, y2] representation
    bbox_list = []
    for bbox in bboxes['bboxes']:
        x1, y1, x2, y2 = bbox['bbox_pixels']['x1'], bbox['bbox_pixels']['y1'], bbox['bbox_pixels']['x2'], bbox['bbox_pixels']['y2']
        w, h = bbox['bbox']['width'], bbox['bbox']['height']
        if w * h < filter_threshold:    # background bbox filtering
            bbox_list.append([x1, y1, x2, y2])
    return bbox_list


def process_one_file(file_path, bbox_path, model, processor, overlap_threshold, device, output_dir, start_idx=0, fragment_threshold=0.02):
    file_basename = os.path.basename(file_path).split('_layer_')[0]
    predicted_layer_idx = os.path.basename(file_path).split('_layer_')[1].split('.')[0]
    
    if predicted_layer_idx == "0": # handle background, direct store and return
        image = Image.open(file_path).convert("RGBA")
        image.save(os.path.join(output_dir, f"{file_basename}_{start_idx}.png"))
        return start_idx + 1
    
    image = Image.open(file_path).convert("RGBA")
    # convert to RGB, if alpha channel is 0, replace with (0, 0, 0) (Black)
    if image.mode == 'RGBA':
        r, g, b, a = image.split()
        rgb_image = Image.merge("RGB", (r, g, b))
        alpha_np = np.array(a)
        alpha_np_quantized = (alpha_np / 255.0 > 0.5).astype(np.uint8)
        # # save original alpha_np as png
        # alpha_np_image = Image.fromarray((alpha_np_quantized * 255).astype(np.uint8)).convert("L")
        # alpha_np_image.save(os.path.join(output_dir, f"{file_basename}_{start_idx}_alpha_np_original_debug.png"))
        rgb_np = np.array(rgb_image)
        rgb_np[alpha_np == 0] = [0, 0, 0]
        image = Image.fromarray(rgb_np)
        # # save converted image as png for debugging
        # image.save(os.path.join(output_dir, f"{file_basename}_{start_idx}_converted_debug.png"))
    image_np = np.array(image)

    # load bbox
    bboxes = read_bbox_file(bbox_path) # list of bboxes
    bboxes = sort_bboxes_by_area(bboxes)
    bboxes = filter_bboxes_by_overlap(bboxes, overlap_threshold=overlap_threshold, verbose=True) # debugging
    
    if bboxes == []:    # if no bbox detected, skip
        print("No valid bbox detected, skipping...")
        return start_idx

    inputs = processor(images=image_np, input_boxes=[bboxes], return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        pred_masks = outputs.pred_masks.cpu()  # (B=1, num_boxes, C=3, H, W)
        iou_scores = outputs.iou_scores.cpu()  # (num_boxes,)

    # for each mask, select the one with highest iou score
    masks = []
    for i in range(len(bboxes)):
        max_iou_index = iou_scores[0][i].argmax()
        mask_logits = pred_masks[0][i][max_iou_index]  # (H, W)
        mask = torch.sigmoid(mask_logits).numpy()
        # resize mask to image size
        mask_resized = np.array(Image.fromarray(mask).resize(image.size, resample=Image.BILINEAR))
        # # quantize the mask
        # print(np.mean(mask_resized))
        # First apply alpha mask to prevent predictions in transparent regions
        mask_filtered = mask_resized * alpha_np_quantized
        # Then threshold the alpha-filtered mask
        mask_quantized = (mask_filtered > 0.5).astype(np.uint8)
        # # save mask_quantized and alpha_np as png for debugging (black and white)
        # mask_quantized_image = Image.fromarray(mask_quantized * 255).convert("L")
        # alpha_np_image = Image.fromarray(alpha_np_quantized * 255).convert("L")
        # mask_quantized_image.save(os.path.join(output_dir, f"{file_basename}_{i+start_idx}_mask_quantized_debug.png"))
        # alpha_np_image.save(os.path.join(output_dir, f"{file_basename}_{i+start_idx}_alpha_np_debug.png"))
        # print(np.mean(mask_quantized))
        if mask_quantized.sum() < fragment_threshold * area(bboxes[i]):
            print(f"Fragment too small, skipping... {mask_quantized.sum()} < {fragment_threshold * area(bboxes[i])}")
            continue
        masks.append(mask_quantized)


    base_filename = os.path.basename(file_path).replace('.png', '')
    # Use enumerate to ensure continuous numbering even when some masks are filtered out
    for save_idx, mask in enumerate(masks):
        # output: select the region of the image corresponding to the mask, otherwise set alpha=0 to mask out the rest
        output_np = np.array(image) * mask[:, :, None]
        output_image = Image.fromarray(output_np).convert("RGBA")
        alpha_channel = Image.fromarray((mask * 255).astype(np.uint8))
        output_image.putalpha(alpha_channel)
        output_image.save(os.path.join(output_dir, f"{file_basename}_{save_idx+start_idx}.png"))
        # print(f"Saved {file_basename}_{save_idx+start_idx}.png") # debugging
    # Return the next available index (start_idx + number of masks actually saved)
    return start_idx + len(masks)

def inference(args):
    layerd_output_dir = args.layerd_output
    bbox_dir = args.bbox_dir
    output_dir = args.output_dir
    device = args.device
    checkpoint_path = args.checkpoint_path
    overlap_threshold = args.overlap_threshold
    fragment_threshold = args.fragment_threshold
    
    os.makedirs(output_dir, exist_ok=True)

    model, processor = load_model(device, checkpoint_path)

    layerd_files = sorted(glob.glob(os.path.join(layerd_output_dir, '*')))
    base_filename = ''
    for file_path in tqdm(layerd_files, desc="Generating SAM outputs"):
        filename = os.path.basename(file_path).replace('.png', '')
        if base_filename != os.path.basename(file_path).split('_layer_')[0]:
            start_idx = 0
            base_filename = os.path.basename(file_path).split('_layer_')[0]

        bbox_path = None
        if bbox_dir is not None:
            bbox_path = os.path.join(bbox_dir, f"{filename}.json")
            if not os.path.exists(bbox_path):
                print(f"Warning: BBox file {bbox_path} does not exist. Skipping {filename}.")
                continue

        start_idx = process_one_file(file_path, bbox_path, model, processor, overlap_threshold, device, output_dir, start_idx, fragment_threshold)

def parse_args():
    parser = argparse.ArgumentParser(description="SAM Inference with LayerD Output")
    parser.add_argument('--layerd_output', type=str, required=True, help='Directory containing LayerD output images')
    parser.add_argument('--bbox_dir', type=str, default=None, help='Directory containing bounding box JSON files')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save output results')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to run inference on')
    parser.add_argument('--checkpoint_path', type=str, default=None, help='Path to model checkpoint')
    parser.add_argument('--overlap_threshold', type=float, default=0.5, help='Overlap threshold for filtering bboxes')
    parser.add_argument('--fragment_threshold', type=float, default=0.02, help='Fragment threshold for filtering small fragments')
    return parser.parse_args()


if __name__=="__main__":
    args = parse_args()
    inference(args)
