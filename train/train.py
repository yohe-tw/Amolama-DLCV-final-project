import os, random, shutil
# [Fix] 記憶體碎片化管理 (這行必須在 import torch 之前)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import LambdaLR

from tqdm import tqdm
# [Fix] 改用 bitsandbytes 的 8-bit 優化器
import bitsandbytes as bnb 
from diffusers import FluxTransformer2DModel
from diffusers.configuration_utils import FrozenDict
from transformers import BitsAndBytesConfig 

from models.mmdit import CustomFluxTransformer2DModel
from models.pipeline import CustomFluxPipelineCfgLayer, CustomFluxPipeline
from models.multiLayer_adapter import MultiLayerAdapter
from tools.tools import save_checkpoint, load_checkpoint, load_config, seed_everything, get_input_box, set_lora_into_transformer, build_layer_mask, encode_target_latents, get_timesteps
from tools.dataset import LayoutTrainDataset, collate_fn


def train(config_path):
    config = load_config(config_path)
    seed_everything(config.get("seed", 1234))
    
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device found.")
    device = torch.device("cuda")
    
    print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # 4-bit Config
    nf4_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    
    model_id = config.get('transformer_varient', config['pretrained_model_name_or_path'])
    config_path = FluxTransformer2DModel.load_config(model_id, subfolder="transformer")
    config_path["_class_name"] = "CustomSD3Transformer2DModel"
    config_path["max_layer_num"] = config['max_layer_num']
    mmdit_config = FrozenDict(config_path)

    # ================= Load Base (4-bit) =================
    print("[INFO] Loading Base Transformer in 4-bit...", flush=True)
    transformer = FluxTransformer2DModel.from_pretrained(
        model_id,
        subfolder="transformer",
        quantization_config=nf4_config,
        torch_dtype=torch.bfloat16,
        cache_dir=config.get('cache_dir', None),
        revision=config.get('revision', None),
        variant=config.get('variant', None),
        low_cpu_mem_usage=True, 
        **config_path 
    )
    
    transformer.__class__ = CustomFluxTransformer2DModel
    if not hasattr(transformer, 'layer_pe'):
        hidden_dim = transformer.inner_dim 
        transformer.layer_pe = nn.Embedding(config['max_layer_num'], hidden_dim).to(device=device, dtype=torch.bfloat16)
        nn.init.normal_(transformer.layer_pe.weight, std=0.02)
    
    transformer.requires_grad_(False)

    # ================= Load Adapter (4-bit) =================
    print("[INFO] Preparing Adapter...", flush=True)
    if config.get('pretrained_adapter_path') and config['pretrained_adapter_path'].strip() != "":
        multiLayer_adapter = MultiLayerAdapter.from_pretrained(
            config['pretrained_adapter_path'],
            quantization_config=nf4_config,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    else:
        print("[WARN] No pretrained adapter. Creating fresh Adapter via CPU offload...", flush=True)
        adapter_cpu = MultiLayerAdapter.from_config(mmdit_config).to(dtype=torch.bfloat16)
        
        tmp_path = os.path.join(config.get('output_dir', './'), "tmp_adapter_init")
        os.makedirs(tmp_path, exist_ok=True)
        adapter_cpu.save_pretrained(tmp_path, safe_serialization=True)
        del adapter_cpu
        torch.cuda.empty_cache()
        
        multiLayer_adapter = MultiLayerAdapter.from_pretrained(
            tmp_path,
            quantization_config=nf4_config,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        try: shutil.rmtree(tmp_path) 
        except: pass

    if not hasattr(multiLayer_adapter, 'layer_pe'):
        hidden_dim = multiLayer_adapter.inner_dim
        multiLayer_adapter.layer_pe = nn.Embedding(config['max_layer_num'], hidden_dim).to(device=device, dtype=torch.bfloat16)
        nn.init.normal_(multiLayer_adapter.layer_pe.weight, std=0.02)

    multiLayer_adapter.max_layer_num = config['max_layer_num']
    transformer.max_layer_num = config['max_layer_num']
    multiLayer_adapter.set_layerPE(transformer.layer_pe, transformer.max_layer_num)
    multiLayer_adapter.requires_grad_(False)
    
    print(f"[INFO] Models loaded. VRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # ================= LoRA =================
    if config.get('pretrained_lora_dir') and config['pretrained_lora_dir'].strip() != "":
        lora_state_dict = CustomFluxPipeline.lora_state_dict(config['pretrained_lora_dir'])
        CustomFluxPipeline.load_lora_into_transformer(lora_state_dict, None, transformer)

    if 'artplus_lora_dir' in config and config['artplus_lora_dir'].strip() != "":
        lora_state_dict = CustomFluxPipeline.lora_state_dict(config['artplus_lora_dir'])
        CustomFluxPipeline.load_lora_into_transformer(lora_state_dict, None, transformer)

    # ================= Pipeline =================
    pipeline = CustomFluxPipelineCfgLayer.from_pretrained(
        config['pretrained_model_name_or_path'],
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)

    pipeline.set_multiLayerAdapter(multiLayer_adapter)
    pipeline.multiLayerAdapter.gradient_checkpointing = True

    lora_rank = int(config.get("lora_rank", 16))
    lora_alpha = float(config.get("lora_alpha", 16))
    lora_dropout = float(config.get("lora_dropout", 0.0))
    
    set_lora_into_transformer(pipeline.transformer, lora_rank, lora_alpha, lora_dropout)
    set_lora_into_transformer(pipeline.multiLayerAdapter, lora_rank, lora_alpha, lora_dropout)
    
    pipeline.transformer.requires_grad_(False)
    pipeline.multiLayerAdapter.requires_grad_(False)
    pipeline.transformer.train()
    pipeline.multiLayerAdapter.train()
    
    for n, param in pipeline.transformer.named_parameters():
        if 'lora' in n or 'layer_pe' in n: param.requires_grad = True
        else: param.requires_grad = False
            
    for n, param in pipeline.multiLayerAdapter.named_parameters():
        if 'lora' in n or 'layer_pe' in n: param.requires_grad = True
        else: param.requires_grad = False

    n_trainable = sum(p.numel() for p in pipeline.transformer.parameters() if p.requires_grad)
    print(f"[INFO] Trainable params: {n_trainable/1e6:.2f}M", flush=True)

    # ================= [Fix] Optimizer: AdamW8bit =================
    print("[INFO] Using 8-bit AdamW optimizer to save VRAM.", flush=True)
    params = [p for p in pipeline.transformer.parameters() if p.requires_grad]
    params_adapter = [p for p in pipeline.multiLayerAdapter.parameters() if p.requires_grad]
    
    # 使用 8-bit Optimizer
    optimizer = bnb.optim.AdamW8bit(params, lr=1e-4, weight_decay=1e-2)
    optimizer_adapter = bnb.optim.AdamW8bit(params_adapter, lr=1e-4, weight_decay=1e-2)
    
    scheduler = LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
    scheduler_adapter = LambdaLR(optimizer_adapter, lr_lambda=lambda step: 1.0)

    dataset = LayoutTrainDataset(data_dir = config['data_dir'], split="train")
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0, collate_fn=collate_fn)

    max_steps = int(config.get("max_steps", 1000))
    log_every = int(config.get("log_every", 50))
    save_every = int(config.get("save_every", 500))
    accum_steps = int(config.get("accum_steps", 1))
    out_dir = config.get("output_dir", "./rf_lora_out")
    os.makedirs(out_dir, exist_ok=True)
    tb_writer = SummaryWriter(out_dir)

    num_inference_steps = config.get("num_inference_steps", 28)
    
    start_step = 0
    # Resume logic omitted for brevity in V7 fix, usually not needed for fresh start
    
    pbar = tqdm(total=max_steps, desc="train", initial=start_step)
    step = start_step

    while step < max_steps:
        for batch in loader:
            if step >= max_steps: break

            pixel_RGB = batch["pixel_RGB"].to(device=device, dtype=torch.bfloat16)
            pixel_RGB = pipeline.image_processor.preprocess(pixel_RGB[0])
            H = int(batch["height"][0])    
            W = int(batch["width"][0])
            adapter_img = batch["whole_img"][0]
            caption = batch["caption"][0]
            layer_boxes = get_input_box(batch["layout"][0])

            with torch.no_grad():
                prompt_embeds, pooled_prompt_embeds, text_ids = pipeline.encode_prompt(
                    prompt=caption, prompt_2=None, num_images_per_prompt=1, max_sequence_length=512
                )
                prompt_embeds = prompt_embeds.to(device=device, dtype=torch.bfloat16)
                pooled_prompt_embeds = pooled_prompt_embeds.to(device=device, dtype=torch.bfloat16)
                text_ids = text_ids.to(device=device, dtype=torch.bfloat16)

                adapter_image, _, _ = pipeline.prepare_image(
                    image=adapter_img, width=W, height=H, batch_size=1, num_images_per_prompt=1, device=device, dtype=pipeline.transformer.dtype
                )

            x0, latent_image_ids = encode_target_latents(pipeline, pixel_RGB.unsqueeze(0), n_layers=len(layer_boxes), list_layer_box=layer_boxes)
            _, L, C_lat, H_lat, W_lat = x0.shape

            x1 = torch.randn_like(x0)
            image_seq_len = latent_image_ids.shape[0]
            timesteps = get_timesteps(pipeline, image_seq_len=image_seq_len, num_inference_steps=num_inference_steps, device=device)
            t = timesteps[random.randint(0, len(timesteps)-1)].to(device=device, dtype=torch.float32)
            t_b = (t.expand(x0.shape[0]).to(x0.dtype).view(1, 1, 1, 1, 1)) / 1000.0
            xt = (1.0 - t_b) * x0 + t_b * x1
            v_star = x1 - x0
            mask = build_layer_mask(L, H_lat, W_lat, layer_boxes).to(device=device, dtype=x0.dtype).unsqueeze(0)

            guidance = None # Train mode typically no CFG

            (adapter_block_samples, adapter_single_block_samples) = pipeline.multiLayerAdapter(
                hidden_states=xt, list_layer_box=layer_boxes, adapter_cond=adapter_image, conditioning_scale=1.0, timestep=t/1000,
                guidance=guidance, pooled_projections=pooled_prompt_embeds, encoder_hidden_states=prompt_embeds, txt_ids=text_ids, img_ids=latent_image_ids, return_dict=False
            )

            v_pred = pipeline.transformer(
                hidden_states=xt,
                adapter_block_samples=[s.to(dtype=pipeline.transformer.dtype) for s in adapter_block_samples],
                adapter_single_block_samples=[s.to(dtype=pipeline.transformer.dtype) for s in adapter_single_block_samples] if adapter_single_block_samples else None,
                list_layer_box=layer_boxes, encoder_hidden_states=prompt_embeds, pooled_projections=pooled_prompt_embeds, timestep=t/1000,
                img_ids=latent_image_ids, txt_ids=text_ids, guidance=guidance, return_dict=False
            )[0] 

            mse = ((v_pred - v_star) ** 2).mean(dim=2, keepdim=True)
            loss = (mse * mask).sum() / (mask.sum() + 1e-8)
            loss = loss / accum_steps
            loss.float().backward()
            
            if (step + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                optimizer.step()
                optimizer_adapter.step()
                scheduler.step()
                scheduler_adapter.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_adapter.zero_grad(set_to_none=True)
                tb_writer.add_scalar("loss", loss.item(), step)

            step += 1
            if step % log_every == 0:
                pbar.set_postfix(loss=float(loss.detach().cpu()))
                pbar.update(log_every)

            if step % save_every == 0 or step == max_steps:
                save_checkpoint(pipeline.transformer, pipeline.multiLayerAdapter, optimizer, optimizer_adapter, scheduler, scheduler_adapter, step, out_dir)

    pbar.close()
    print("[DONE] Training finished.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config_path", type=str, required=True)
    args = parser.parse_args()
    train(args.config_path)