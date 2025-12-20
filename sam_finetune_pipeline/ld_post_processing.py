# Post-processing for the LaMa inpainting output
import os
import glob
import argparse
from PIL import Image
import numpy as np
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lama_output_dir', type=str, required=True, help='Path to the LaMa inpainting output directory')
    parser.add_argument('--mask_prediction_dir', type=str, required=True, help='Path to the mask prediction output directory')
    parser.add_argument('--output_dir', type=str, required=True, help='Path to the output directory')
    return parser.parse_args()

def process_single_image(lama_output_path, sam_mask_path, amodal_mask_path, output_path):
    # Load the LaMa inpaintint output images
    lama_output_image = Image.open(lama_output_path)
    # Load the SAM mask images
    sam_mask_image = Image.open(sam_mask_path).convert('L') # convert to binary mask
    # Load the Amodal mask images
    amodal_mask_image = Image.open(amodal_mask_path).convert('L') # convert to binary mask
    # Cut out the LaMa inpainting output from the original image by the union of the amodal mask and the sam mask.
    union_mask = np.logical_or(amodal_mask_image, sam_mask_image) * 255
    # Cut out the LaMa inpainting output from the original image by the union mask.
    final_image = Image.new('RGBA', lama_output_image.size, (0, 0, 0, 0))   # create a empty image with the same size as the LaMa inpainting output image
    final_image.paste(lama_output_image, mask=Image.fromarray(union_mask.astype(np.uint8)))  # paste the LaMa inpainting output image into the final image by the union mask
    # Save the final image
    final_image.save(output_path)

def process_images(lama_output_dir, mask_prediction_dir, output_dir):
    # lama_output_filename_format: lama_output_dir/{image_name}_mask{i:03d}.png
    # mask_prediction_filename_format: mask_prediction_dir/{image_name}/{i}_{mask_type}_mask.png
    # output_filename_format: output_dir/{image_name}_{i}.png
    os.makedirs(output_dir, exist_ok=True)
    lama_output_image_list = glob.glob(os.path.join(lama_output_dir, '*.png'))
    for lama_output_image_path in tqdm(lama_output_image_list):
        image_name = os.path.basename(lama_output_image_path).split('.')[0]
        # parse the filename by find the keyword '_mask' and the number after it
        filename, i = image_name.split('_mask')
        i = int(i)
        sam_mask_path = os.path.join(mask_prediction_dir, filename, f"{i}_sam_mask.png")
        amodal_mask_path = os.path.join(mask_prediction_dir, filename, f"{i}_amodal_mask.png")
        output_path = os.path.join(output_dir, f"{filename}_{i}.png")
        process_single_image(lama_output_image_path, sam_mask_path, amodal_mask_path, output_path)
    print(f"Processed {len(lama_output_image_list)} images")


if __name__ == "__main__":
    args = parse_args()
    process_images(args.lama_output_dir, args.mask_prediction_dir, args.output_dir)
