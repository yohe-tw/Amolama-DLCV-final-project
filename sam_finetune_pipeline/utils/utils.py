import numpy as np
import random
import yaml
import torch
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.optim.lr_scheduler import SequentialLR

# load config as dotdict
class DotDict(dict):
    def __getattr__(*args):         
        val = dict.get(*args)         
        return DotDict(val) if type(val) is dict else val   

    __setattr__ = dict.__setitem__    
    __delattr__ = dict.__delitem__

def convert_tensor_to_numpy(tensor, is_squeeze=True):
    if is_squeeze:
        tensor = tensor.squeeze()
    if tensor.requires_grad:
        tensor = tensor.detach()
    if tensor.is_cuda:
        tensor = tensor.cpu()
    return tensor.numpy()

def _convert_scientific_notation(obj):
    """Recursively convert string scientific notation to float in nested dicts/lists."""
    if isinstance(obj, dict):
        return {k: _convert_scientific_notation(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_scientific_notation(item) for item in obj]
    elif isinstance(obj, str):
        # Try to convert string to float if it looks like scientific notation
        try:
            # Check if string contains 'e' or 'E' and looks like a number
            if 'e' in obj.lower() and any(c.isdigit() for c in obj):
                return float(obj)
        except (ValueError, AttributeError):
            pass
    return obj

def load_config(path):
    with open(path, 'r') as file:
        config = yaml.safe_load(file)
    # Convert any string scientific notation to float
    config = _convert_scientific_notation(config)
    config = DotDict(config)
    return config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
def setup_lr_scheduler(optimizer, args, batches_per_epoch):
    # Get learning rates for calculating min_lr
    lr = args.train.lr
    
    # Calculate min_lr based on min_lr_ratio if present, otherwise use min_lr directly
    min_lr = args.train.min_lr
    total_iters = (args.train.epochs - args.train.warmup_epochs) * batches_per_epoch // args.train.gradient_accumulation_steps
    
    if args.train.warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, 
            total_iters=args.train.warmup_epochs * batches_per_epoch // args.train.gradient_accumulation_steps
        )
    
    if args.train.lr_scheduler == 'cosine':
        # CosineAnnealingLR with eta_min for all param groups
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_iters, eta_min=min_lr
        )
    elif args.train.lr_scheduler == 'linear':
        # LinearLR with end_factor
        main_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=args.train.min_lr,
            total_iters=total_iters
        )
    else:
        raise ValueError(f'Unknown lr_scheduler: {args.train.lr_scheduler}')
    
    if args.train.warmup_epochs > 0:
        lr_scheduler = SequentialLR(
            optimizer, schedulers=[warmup, main_scheduler], 
            milestones=[args.train.warmup_epochs * batches_per_epoch // args.train.gradient_accumulation_steps]
        )
    else:
        lr_scheduler = main_scheduler
    return lr_scheduler

def ema_scheduler(ema_start, ema_end, total_steps):
    return torch.linspace(ema_start, ema_end, total_steps)

def ema_update(model, ema_model, ema_decay):
    model_params = dict(model.named_parameters())
    ema_model_params = dict(ema_model.named_parameters())
    for name in model_params.keys():
        ema_model_params[name].data.mul_(ema_decay).add_(model_params[name].data, alpha=1 - ema_decay)
    
    return ema_model