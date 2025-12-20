# prepare the folder structure for inpainting

import os
import shutil
import glob

def traverse_input_folder(folder_path):
    '''
    input_folder structure:
    input_folder/
    -- bbox_predictions/
    ---- image_name_001.json
    ---- image_name_002.json
    ---- ...
    -- mask_predictions/
    ---- image_name_001/
    ------ original_image.png
    ------ bbox_info.json
    ------ {layer_id}_amodal_mask.png
    ------ {layer_id}_inpainting_mask.png
    ------ {layer_id}_sam_mask.png
    ------ ...
    ---- image_name_002/
    ------ original_image.png
    ------ bbox_info.json
    ------ {layer_id}_amodal_mask.png
    ------ {layer_id}_inpainting_mask.png
    ------ {layer_id}_sam_mask.png
    ------ ...
    ---- ...
    '''
    bbox_predictions = glob.glob(os.path.join(folder_path, "bbox_predictions", "*.json"))
    mask_predictions = glob.glob(os.path.join(folder_path, "mask_predictions", "*.png"))

# LaMa inpainting
def prepare_lama_inpainting(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    