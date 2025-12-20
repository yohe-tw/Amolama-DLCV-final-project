import os
import sys

current_script_path = os.path.abspath(__file__)
model_dir = os.path.dirname(current_script_path)
project_root = os.path.dirname(os.path.dirname(model_dir))
if project_root not in sys.path:
    sys.path.append(project_root)
    
current_dir = os.getcwd()
external_repo_path = os.path.abspath(os.path.join(current_dir, "../EfficientSAM"))
if external_repo_path not in sys.path:
    sys.path.append(external_repo_path)

import torch
from transformers import Sam2Model, Sam2Config, Sam2Processor


def load_sam(model_name: str, checkpoint_path = None):
    model = Sam2Model.from_pretrained(model_name)
    processor = Sam2Processor.from_pretrained(model_name)
    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        print(f"Checkpoint loaded from {checkpoint_path}")
    else:
        print("No checkpoint provided, using pretrained model")
    # make sure we only compute gradients for mask decoder
    for name, param in model.named_parameters():
        if name.startswith("vision_encoder") or name.startswith("prompt_encoder"):
            param.requires_grad_(False)
    # print the module that require grad, and the number of parameters
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"{name}: {param.numel()}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    print(f"Frozen parameters: {sum(p.numel() for p in model.parameters() if not p.requires_grad)}")
    return model, processor

def load_efficient_sam():
    print(f"Temporarily switching context to: {external_repo_path}")

    try:
        # 3. CHANGE DIRECTORY (The Fix)
        os.chdir(external_repo_path)

        # 4. Import and Load
        # If EfficientSAM/efficient_sam/build... exists:
        from efficient_sam.build_efficient_sam import build_efficient_sam_vitt
        
        # This function will now find its hardcoded checkpoints successfully
        efficientsam = build_efficient_sam_vitt()
        print("Model loaded successfully!")
    except ImportError as e:
        print(f"Import Error: {e}")
        # Helpful tip: check if the folder name inside EfficientSAM matches the import
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        # 5. RESTORE DIRECTORY (Crucial)
        # Always go back to your original folder, even if errors happen
        os.chdir(current_dir)
        print(f"Context restored to: {os.getcwd()}")

    return efficientsam


# If need any customized model, e.g. sam with additional layers, define here

if __name__ == "__main__":
    model_name = "facebook/sam2.1-hiera-base-plus"
    model, processor = load_sam(model_name)
    # print(model)
    # predict with dummy data
    prediction = model.forward(pixel_values=torch.randn(1, 3, 1024, 1024))    
    print("SAM model prediction successful!")
    
    efficientsam = load_efficient_sam()
    # print(efficientsam)
    # predict with dummy data
    # efficientsam_prediction = efficientsam.forward(torch.randn(1, 3, 1024, 1024))
    # print("EfficientSAM model prediction successful!")