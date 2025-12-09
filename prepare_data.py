import os
import json
import numpy as np
from datasets import load_dataset
from tqdm import tqdm
from PIL import Image

# ================= 設定區 =================
SOURCE_ROOT = "./piccollage_dataset"
OUTPUT_ROOT = "./CLD_Train_Data"
# =========================================

def process_dataset():
    # 建立輸出目錄
    os.makedirs(os.path.join(OUTPUT_ROOT, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_ROOT, "layers"), exist_ok=True)
    
    print("正在讀取 Parquet 資料集...")
    try:
        dataset = load_dataset("parquet", data_dir=os.path.join(SOURCE_ROOT, "data"), split="train")
    except Exception as e:
        print(f"嘗試 fallback 讀取: {e}")
        dataset = load_dataset(SOURCE_ROOT, split="train")

    metadata_list = []
    print(f"成功讀取 {len(dataset)} 筆資料，開始轉換...")

    for idx, sample in enumerate(tqdm(dataset)):
        # 1. 處理合成大圖 (Canvas) -> 對應 Key: 'preview'
        image_filename = f"design_{idx:06d}.png"
        
        # 根據 inspect_data 結果，合成圖在 'preview'
        canvas_img = sample.get('preview')
        
        # 防呆：如果 preview 是 None，試試看能不能用第一層當背景，或是跳過
        if canvas_img is None:
            print(f"Warning: Sample {idx} has no preview image, skipping.")
            continue

        # 確保是 PIL Image
        if not isinstance(canvas_img, Image.Image):
            # 有時是 list 包著
            if isinstance(canvas_img, list) and len(canvas_img) > 0:
                canvas_img = canvas_img[0]
            else:
                continue

        # 存合成圖
        canvas_save_path = os.path.join(OUTPUT_ROOT, "images", image_filename)
        canvas_img.save(canvas_save_path)
        
        # 2. 處理圖層 (Layers)
        layers_info = []
        
        # 使用 'left' 的長度來判斷有多少圖層
        # 注意：這些欄位現在是直接在 sample 裡的 lists
        layer_count = len(sample['left'])
        
        for i in range(layer_count):
            # 取得幾何資訊
            x1 = sample['left'][i]
            y1 = sample['top'][i]
            w = sample['width'][i]
            h = sample['height'][i]
            x2 = x1 + w
            y2 = y1 + h
            
            # 取得圖層圖片 -> 對應 Key: 'image'
            # 注意：sample['image'] 是一個 list of images
            layer_img = sample['image'][i]
            
            # 如果圖層圖片是 None (例如純文字沒 render)，跳過或處理
            if layer_img is None: 
                continue

            # --- 處理 Opacity (0-1) -> 對應 Key: 'opacity' ---
            opacity = sample['opacity'][i]
            
            # 如果有透明度且不為 1 (且不是 None)
            if opacity is not None and opacity < 1.0:
                layer_img = layer_img.convert("RGBA")
                r, g, b, a = layer_img.split()
                # Alpha 通道 * opacity
                a = a.point(lambda p: int(p * opacity))
                layer_img = Image.merge("RGBA", (r, g, b, a))
            
            # 存圖層
            layer_filename = f"design_{idx:06d}_layer_{i:02d}.png"
            layer_save_path = os.path.join(OUTPUT_ROOT, "layers", layer_filename)
            layer_img.save(layer_save_path)

            # 記錄 Metadata
            # 取得額外資訊供 Novelty 使用
            elem_type = sample['type'][i] if 'type' in sample else 'unknown'
            text_content = sample['text'][i] if 'text' in sample else ""
            
            layers_info.append({
                "layer_idx": i,
                "bbox": [x1, y1, x2, y2],
                "image_path": os.path.join("layers", layer_filename),
                "type": elem_type, 
                "text_content": text_content
            })

        # 加入總表
        metadata_list.append({
            "composite_image_path": os.path.join("images", image_filename),
            "layers": layers_info
        })

    # 輸出 JSON
    with open(os.path.join(OUTPUT_ROOT, "meta_train.json"), 'w') as f:
        json.dump(metadata_list, f, indent=4)
        
    print(f"轉換完成！資料已儲存至 {OUTPUT_ROOT}")

if __name__ == "__main__":
    process_dataset()