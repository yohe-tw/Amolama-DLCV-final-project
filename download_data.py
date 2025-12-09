from huggingface_hub import snapshot_download

# 這會把 dataset 下載到當前目錄下的 piccollage_dataset 資料夾
snapshot_download(
    repo_id="WalkerHsu/DLCV2025_final_project_piccollage",
    repo_type="dataset",
    local_dir="./piccollage_dataset",
    local_dir_use_symlinks=False  # 確保下載的是真實檔案
)
print("下載完成！")
