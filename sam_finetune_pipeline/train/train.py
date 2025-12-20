import os, shutil
import torch, torchvision
import torchvision.transforms as T
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.utils import *
from model.load_sam_model import load_sam
from utils.saver import Saver
from train.loss_fn import SAMLoss
from dataset.dataset import SamFineTuneDataset, generate_split
from dataset.augmentation import Augmentation
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np
import random
from transformers import Sam2Processor
import argparse


def sam_collate_fn(batch):
    """
    Custom collate function for SAM.
    Images are PIL Images (will be processed by processor), masks are tensors.
    """
    images = [sample['image'] for sample in batch]  # List of PIL Images
    masks = [sample['mask'] for sample in batch]  # List of lists of masks
    bboxes = [sample['bbox'] if 'bbox' in sample and sample['bbox'] else [] for sample in batch]
    return {
        'image': images,
        'mask': masks,
        'bbox': bboxes if any(bboxes) else None
    }

def train(args, model, processor):
    # initialize configuration
    saver = Saver(args.save_dir, val=True, use_accuracy=False)
    train_files, val_files = generate_split(args.dataset.image_dir, val_split_ratio=args.dataset.val_split_ratio)
    # Don't apply image transforms - processor will handle image preprocessing
    image_transform = None
    mask_transform = T.Compose([
        T.ToTensor(),
        T.Resize((256, 256), interpolation=T.InterpolationMode.NEAREST),
    ])
    augmentation = Augmentation(
        color_jitter=args.augmentation.color_jitter,
        brightness=args.augmentation.brightness,
        contrast=args.augmentation.contrast,
        saturation=args.augmentation.saturation,
        random_grayscale=args.augmentation.random_grayscale
    )
    train_dataset = SamFineTuneDataset(
        image_dir=args.dataset.image_dir,
        image_list=train_files,
        mask_dir=args.dataset.mask_dir,
        bbox_dir=args.dataset.bbox_dir,
        image_transform=image_transform,
        mask_transform=mask_transform,
        max_samples=args.dataset.max_samples,
        augmentation=augmentation if args.augmentation.use_augmentation else None
    )
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.train.batch_size,
        shuffle=True,
        num_workers=args.train.num_workers,
        prefetch_factor=args.train.prefetch_factor,
        pin_memory=True,
        collate_fn=sam_collate_fn
    )
    val_dataset = SamFineTuneDataset(
        image_dir=args.dataset.image_dir,
        image_list=val_files,
        mask_dir=args.dataset.mask_dir,
        bbox_dir=args.dataset.bbox_dir,
        image_transform=image_transform,
        mask_transform=mask_transform,
        max_samples=args.dataset.max_samples,
        augmentation=None
    )
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=args.train.batch_size,
        shuffle=False,
        num_workers=args.train.num_workers,
        prefetch_factor=args.train.prefetch_factor,
        pin_memory=True,
        collate_fn=sam_collate_fn
    )
    
    # Move model to device
    device = torch.device(args.train.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # setup optimizer with separate learning rates for vision encoder
    # SAM2-style: vision encoder gets lower learning rate
    param_groups = []
    
    # Get base_lr (use 'lr' if 'base_lr' not present for backward compatibility)
    lr = args.train.lr
    weight_decay = args.train.weight_decay

    # loss function
    loss_fn = SAMLoss(
        mask_bce_weight=args.loss.mask_bce_weight,
        dice_weight=args.loss.dice_weight,
        iou_weight=args.loss.iou_weight,
        use_soft_selection=args.loss.use_soft_selection,
        soft_temp=args.loss.soft_temp,
        eps=args.loss.eps
    )
    print(args.loss.mask_bce_weight, args.loss.dice_weight, args.loss.iou_weight, args.loss.use_soft_selection, args.loss.soft_temp, args.loss.eps)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    # setup lr scheduler
    lr_scheduler = setup_lr_scheduler(optimizer, args, len(train_loader))
    
    # setup EMA model (optional)
    ema_model = None
    if args.train.use_ema:
        from copy import deepcopy
        ema_model = deepcopy(model)
        ema_decays = ema_scheduler(
            args.train.ema_decay_start,
            args.train.ema_decay_end,
            args.train.epochs * len(train_loader)
        )
    
    # setup gradient scaler for mixed precision
    scaler = GradScaler() if args.train.use_amp else None
    
    # training loop
    global_step = 0
    for epoch in range(args.train.epochs):
        # Validation loop (before training, for fast debugging)
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_loader, desc="Validation")):
                images = batch['image']  # List of PIL Images
                masks_list = batch['mask']
                bboxes_list = batch['bbox']
                # print(masks_list)
            
                # Random select k masks from the batch
                min_num_masks = min(len(masks) for masks in masks_list)
                if min_num_masks == 0:
                    continue
                k = random.randint(1, min_num_masks)
                selected_idxs = random.sample(range(min_num_masks), k)
                selected_bboxes = [[bbox_list[i] for i in selected_idxs] for bbox_list in bboxes_list]
                gt_masks = torch.stack([torch.stack([mask_list[i] for i in selected_idxs]) for mask_list in masks_list]) # [B, k, 256, 256]

                inputs = processor(images=images, input_boxes=selected_bboxes, return_tensors="pt").to(device)
                outputs = model(**inputs) # [B, k, Proposal_num (default is 3), H, W]
                pred_masks = outputs.pred_masks # e.g. [1, 5, 3, 256, 256]
                pred_ious = outputs.iou_scores if hasattr(outputs, 'iou_scores') else None
                # somehow calculating the loss for each mask in the batch
                loss = loss_fn(pred_masks, gt_masks, pred_ious)
                val_losses.append(loss['loss_total'].item())
            val_loss = np.mean(val_losses) if len(val_losses) > 0 else 0
            print(f"Validation Loss: {val_loss:.4f}")

        # Save checkpoint (the first epoch can be used as zero-shot inference)
        if epoch % args.train.save_interval == 0:   # save checkpoint every N epochs
            saver.save_model(model, f'checkpoint_epoch_{epoch}.pth')
            if args.train.use_ema:
                saver.save_model(ema_model, f'ema_checkpoint_epoch_{epoch}.pth')

        model.train()
        epoch_losses = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.train.epochs}")
        for batch_idx, batch in enumerate(pbar):
            images = batch['image']  # List of PIL Images
            masks_list = batch['mask']  # List of lists: [[mask1, mask2], [mask3], ...]
            bboxes_list = batch['bbox']
            min_num_masks = min(len(masks) for masks in masks_list)
            if min_num_masks == 0:
                continue
            k = random.randint(1, min_num_masks)
            selected_idxs = random.sample(range(min_num_masks), k)
            selected_bboxes = [[bbox_list[i] for i in selected_idxs] for bbox_list in bboxes_list]
            gt_masks = torch.stack([torch.stack([mask_list[i] for i in selected_idxs]) for mask_list in masks_list]) # [B, k, 256, 256]
            inputs = processor(images=images, input_boxes=selected_bboxes, return_tensors="pt").to(device)
            outputs = model(**inputs) # [B, k, Proposal_num (default is 3), H, W]
            pred_masks = outputs.pred_masks # e.g. [1, 5, 3, 256, 256]
            pred_ious = outputs.iou_scores if hasattr(outputs, 'iou_scores') else None
            loss = loss_fn(pred_masks, gt_masks, pred_ious)
            total_loss = loss['loss_total'] / args.train.gradient_accumulation_steps
            mask_bce_loss = loss['loss_mask_bce'] / args.train.gradient_accumulation_steps
            mask_dice_loss = loss['loss_mask_dice'] / args.train.gradient_accumulation_steps
            iou_loss = loss['loss_iou'] / args.train.gradient_accumulation_steps
            if args.train.use_amp:
                scaler.scale(total_loss).backward()
            else:
                total_loss.backward()

            # Only do optimizer step every accumulation step
            if (batch_idx + 1) % args.train.gradient_accumulation_steps == 0:
                if args.train.use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.train.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.train.max_grad_norm)
                    optimizer.step()

                optimizer.zero_grad()
                lr_scheduler.step()

                if args.train.use_ema:
                    ema_decay = ema_decays[global_step].item()
                    ema_model = ema_update(model, ema_model, ema_decay)

                global_step += 1

            epoch_losses.append(total_loss.item())
            
            # Logging (save logs for each batch, but only update the progress bar every log_interval batches)
            log_str = f"Epoch [{epoch+1}/{args.train.epochs}] Batch [{batch_idx}/{len(train_loader)}] "
            log_str += f"Loss: {total_loss:.4f} (F:{mask_bce_loss:.4f} D:{mask_dice_loss:.4f} I:{iou_loss:.4f}) "
            log_str += f"LR: {optimizer.param_groups[0]['lr']:.6f}\n"
            saver.saver_step(total_loss.item(), log=log_str)

            if batch_idx % args.train.log_interval == 0:
                pbar.set_postfix({'loss': f"{total_loss.item():.4f}"})
        
        # End of epoch
        avg_loss = np.mean(epoch_losses) if len(epoch_losses) > 0 else 0
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}")
        
        # Save epoch info
        saver.saver_epoch(avg_loss, val=val_loss)
        
    # Save final model
    saver.save_model(model, f'checkpoint_epoch_{args.train.epochs}.pth')
    if args.train.use_ema:
        saver.save_model(ema_model, f'ema_checkpoint_epoch_{args.train.epochs}.pth')
    
    print("Training completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/sam_finetune_layerd.yaml')
    args = parser.parse_args()
    config = args.config
    args = load_config(config)
    os.makedirs(args.save_dir, exist_ok=True)
    shutil.copy(config, os.path.join(args.save_dir, 'config.yaml'))
    set_seed(args.train.seed)
    model, processor = load_sam(args.model.name, args.checkpoint_path if 'checkpoint_path' in args else None)
    train(args, model, processor)