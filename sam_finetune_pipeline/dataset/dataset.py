import torch, torchvision
from torch.utils.data import Dataset
import os, glob
from PIL import Image
import json
from tqdm import tqdm
import random
import numpy as np

def generate_split(file_dir, val_split_ratio=0.1):
    file_list = sorted(os.listdir(file_dir))
    random.shuffle(file_list)
    split_index = int(len(file_list) * val_split_ratio)
    train_files, val_files = file_list[split_index:], file_list[:split_index]
    return train_files, val_files
    

class SamFineTuneDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        image_list=None,
        bbox_dir=None,
        image_transform=None,
        mask_transform=None,
        max_samples=float('inf'),
        augmentation=None
    ):
        """
        Args:
            image_dir: Directory with all the images.
            mask_dir: Directory with all the masks.
            bbox_dir: Directory with all the bounding box files (optional, bbox files should be json).
            image_transform: Optional transform to be applied on images.
            mask_transform: Optional transform to be applied on masks.
            max_samples: Maximum number of samples to load.
        """
        self.image_dir = image_dir
        self.image_filenames = sorted(os.listdir(image_dir)) if image_list is None else image_list
        self.mask_dir = mask_dir
        self.bbox_dir = bbox_dir
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        self.augmentation = augmentation
        self.max_samples = max_samples
        self.make_metadatas()
        
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        data = self.metadata[idx]
        # load image and resize to target size
        image = Image.open(os.path.join(self.image_dir, data['image_filename'])).convert("RGB")
        if self.augmentation:
            image = self.augmentation(image)
        
        # load masks and resize to target size
        masks = []
        for mask_file in data['mask_filenames']:
            mask = Image.open(mask_file).convert("L")
            masks.append(mask)

        if self.image_transform:
            image = self.image_transform(image)
        if self.mask_transform:
            masks = [self.mask_transform(mask) for mask in masks]

        sample = {'image': image, 'mask': masks}
        if self.bbox_dir is not None:
            bbox_filename = os.path.splitext(data['image_filename'])[0] + '.json'
            bbox_path = os.path.join(self.bbox_dir, bbox_filename)
            if os.path.exists(bbox_path):
                with open(bbox_path, 'r') as f:
                    bbox_data = json.load(f)
                sample['bbox'] = bbox_data.get('bboxes', [])
            else:
                sample['bbox'] = []

        return sample
    
    def make_metadatas(self):
        
        self.metadata = []
        
        for filename in tqdm(self.image_filenames, desc="Creating metadata"):
            # get mask
            mask_filename = glob.glob(os.path.join(self.mask_dir, os.path.splitext(filename)[0] + '*.*'))   # format {image_id}_{instance_id}.png
            # get bbox
            bbox_filename = os.path.splitext(filename)[0] + '.json'
            self.metadata.append({
                'image_filename': filename,
                'mask_filenames': mask_filename,
                'bbox_filename': bbox_filename if self.bbox_dir is not None else None
            })
            if len(self.metadata) >= self.max_samples:
                break

        return self.metadata
            
            


if __name__ == "__main__":
    # Example usage
    IMAGE_DIR = '/mnt/gestalt/home/WillFu/dlcv/sam2/sam_dataset_bbox/images'
    MASK_DIR = '/mnt/gestalt/home/WillFu/dlcv/sam2/sam_dataset_bbox/masks'
    BBOX_DIR = '/mnt/gestalt/home/WillFu/dlcv/sam2/sam_dataset_bbox/bboxes'
    
    image_transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Resize((1024, 1024), interpolation=torchvision.transforms.InterpolationMode.BILINEAR)
    ])
    mask_transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Resize((1024, 1024), interpolation=torchvision.transforms.InterpolationMode.NEAREST)
    ])
    
    dataset = SamFineTuneDataset(
        image_dir=IMAGE_DIR,
        mask_dir=MASK_DIR,
        bbox_dir=BBOX_DIR,
        image_transform=image_transform,
        mask_transform=mask_transform,
        max_samples=100    # for fast testing
    )
    print(f"Dataset size: {len(dataset)}")
    sample = dataset[0]
    print(f"Sample keys: {sample.keys()}")
    for key in sample:
        if key == 'mask':
            for i, mask in enumerate(sample[key]):
                print(mask)
        elif key == 'bbox':
            print(f"BBox data: {sample[key]}")
        else:
            print(sample[key])