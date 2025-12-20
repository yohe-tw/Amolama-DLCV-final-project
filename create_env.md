# Create Environment

Please make sure you clone this repository with 
```
git clone --recurse-submodules https://github.com/DLCV-Fall-2025/final-project-challenge-2-dontlickcatviolently.git
```

This repository is composed of multiple submodules, to deal with package version compatiablility, creating seperated environment for each module is recommanded.

## YOLOv13
For YOLOv13 environment, run
```
cd yolov13
wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu11torch2.2cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
conda create -n yolov13 python=3.11
conda activate yolov13
pip install -r requirements.txt
pip install -e .
cd ..
```
(If you are miniconda/mamba/micromamba user, change conda to miniconda/mamba/micromamba.)

## SAM2
For SAM2 environment, run 

```
conda create -n sam2 python=3.10
conda activate sam2
cd sam_finetune_pipeline
pip install -r requirements.txt
cd ..
```

## LaMa
For LaMa environment, run
```
% Install conda for Linux, for other OS download miniconda at https://docs.conda.io/en/latest/miniconda.html
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda
$HOME/miniconda/bin/conda init bash

cd lama
conda env create -f conda_env.yml
conda activate lama
conda install pytorch torchvision torchaudio cudatoolkit=10.2 -c pytorch -y
pip install pytorch-lightning==1.2.9

# get best model
curl -LJO https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip
unzip big-lama.zip
cd ..
```

## LayerD (Optional)
For LayerD environment, run
```
cd LayerD
uv sync
cd ..
```

## Download Checkpoint
If you want to download model checkpoint for test inference, run
```
bash get_checkpoints.sh
```

## Download Test Dataset
If you want to download testing data for test inference,
run 
```
bash get_test_dataset.sh
```

## Inference
For inference, you should check the sam_plus_inpainting_pipeline.sh, it provides a pseudo pipeline that you can inference on a target directory with minimal adjustment. If you run everything above correctly, you can direclty run
```
bash sam_plus_inpainting_pipeline.sh
```