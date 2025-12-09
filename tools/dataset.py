import os
import json
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

def collate_fn(batch):
    pixels_RGBA = [torch.stack(item["pixel_RGBA"]) for item in batch]
    pixels_RGB  = [torch.stack(item["pixel_RGB"])  for item in batch]
    pixels_RGBA = torch.stack(pixels_RGBA)
    pixels_RGB  = torch.stack(pixels_RGB)

    return {
        "pixel_RGBA": pixels_RGBA,
        "pixel_RGB": pixels_RGB,
        "whole_img": [item["whole_img"] for item in batch],
        "caption": [item["caption"] for item in batch],
        "height": [item["height"] for item in batch],
        "width": [item["width"] for item in batch],
        "layout": [item["layout"] for item in batch],
    }

class LayoutTrainDataset(Dataset):
    def __init__(self, data_dir, split="train"):
        self.data_dir = data_dir
        
        json_path = os.path.join(data_dir, "meta_train.json")
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"找不到 {json_path}")
            
        with open(json_path, 'r') as f:
            full_data = json.load(f)
            
        split_idx = int(len(full_data) * 0.9)
        if split == "train":
            self.dataset = full_data[:split_idx]
        else:
            self.dataset = full_data[split_idx:]
            
        self.to_tensor = T.ToTensor()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        def rgba2rgb(img_RGBA):
            img_RGB = Image.new("RGB", img_RGBA.size, (128, 128, 128))
            if img_RGBA.mode == 'RGBA':
                img_RGB.paste(img_RGBA, mask=img_RGBA.split()[3])
            else:
                img_RGB.paste(img_RGBA)
            return img_RGB

        whole_path = os.path.join(self.data_dir, item["composite_image_path"])
        whole_img_RGBA = Image.open(whole_path).convert("RGBA")
        whole_img_RGB = rgba2rgb(whole_img_RGBA)
        W, H = whole_img_RGBA.size

        base_layout = [0, 0, W, H]
        layer_image_RGBA = [self.to_tensor(whole_img_RGBA)]
        layer_image_RGB  = [self.to_tensor(whole_img_RGB)]
        layout = [base_layout]

        bg_RGBA = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bg_RGB = Image.new("RGB", (W, H), (128, 128, 128))
        layer_image_RGBA.append(self.to_tensor(bg_RGBA))
        layer_image_RGB.append(self.to_tensor(bg_RGB))
        layout.append(base_layout)

        layers_data = item["layers"][:20] 

        for layer in layers_data:
            l_path = os.path.join(self.data_dir, layer["image_path"])
            img_RGBA = Image.open(l_path).convert("RGBA")
            img_RGB = rgba2rgb(img_RGBA)

            # [Fix] 強制轉為整數 (int) 以避免 PIL resize 報錯
            bbox = [int(coord) for coord in layer["bbox"]]
            x1, y1, x2, y2 = bbox
            w, h = x2 - x1, y2 - y1
            
            # 防呆：避免寬高為 0 或負數
            if w <= 0 or h <= 0: continue

            canvas_RGBA = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            canvas_RGB = Image.new("RGB", (W, H), (128, 128, 128))

            if img_RGBA.size != (w, h):
                # [Fix] w, h 已經是 int 了，這裡安全
                img_RGBA = img_RGBA.resize((w, h), Image.BILINEAR)
                img_RGB = img_RGB.resize((w, h), Image.BILINEAR)

            canvas_RGBA.paste(img_RGBA, (x1, y1))
            canvas_RGB.paste(img_RGB, (x1, y1))

            layer_image_RGBA.append(self.to_tensor(canvas_RGBA))
            layer_image_RGB.append(self.to_tensor(canvas_RGB))
            layout.append([x1, y1, x2, y2])

        return {
            "pixel_RGBA": layer_image_RGBA,
            "pixel_RGB": layer_image_RGB,
            "whole_img": whole_img_RGB,
            "caption": "graphic design", 
            "height": H,
            "width": W,
            "layout": layout,
        }