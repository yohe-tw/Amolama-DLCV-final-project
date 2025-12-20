from datasets import load_dataset
import torchvision.transforms as T
from PIL import Image

# The repository ID is "username/dataset_name"
dataset = load_dataset("WalkerHsu/DLCV2025_final_project_piccollage")

# The variable 'dataset' is now a DatasetDict object 
# which usually contains splits like 'train', 'validation', and 'test'.
with open("dataset_info.txt", "w") as f:
    for prop in dataset['train'].features:
        print(f"{prop}: {dataset['train'].features[prop]}")
        f.write(f"{prop}: {dataset['train'].features[prop]}\n")

    for p in dataset['train'][0]:
        if not isinstance(dataset['train'][0][p], Image.Image):
            print(f"{p}: {dataset['train'][0][p]}")
        else:
            # convert to tensor and print shape
            transform = T.ToTensor()
            tensor_image = transform(dataset['train'][0][p])
            print(f"{p}: {tensor_image.shape}")
            f.write(f"{p}: {tensor_image.shape}\n")
        
    sample = dataset['train'][0]
    print(sample['preview'].size)
    for p in sample['image']:
        print(p.size)