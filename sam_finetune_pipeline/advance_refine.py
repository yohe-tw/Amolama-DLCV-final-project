import cv2
import numpy as np
from sklearn.cluster import KMeans
from PIL import Image

def clean_sam_text_segmentation(sam_mask, image):
    """
    image: 原始圖片 (H, W, 3)
    sam_mask: SAM 輸出的 Mask (H, W), 需為 uint8 格式, 0=背景, >0=前景
    """
    
    # 1. 確保 mask 是二值化 (0 or 1)
    binary_mask = (sam_mask > 0).astype(np.uint8)
    
    # 如果 Mask 裡沒有東西，直接回傳
    if np.sum(binary_mask) == 0:
        return None

    # 2. 取出 Mask 範圍內的像素進行 Clustering
    # 只取 Mask == 1 的位置
    if isinstance(image, Image.Image):
        image = np.array(image)
    masked_pixels = image[binary_mask == 1]
    # 如果像素太少，可能無法做 K-Means，直接回傳原 Mask
    if len(masked_pixels) < 10:
        return sam_mask
    
    # K-Means 分兩群：文字 vs 背景
    # 使用 float32 可以加速 cv2.kmeans，或是繼續用 sklearn
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=5)
    labels = kmeans.fit_predict(masked_pixels)
    
    # 3. 建立 Label Map (把 1D 的 labels 填回 2D 圖片形狀)
    label_map = np.zeros(sam_mask.shape, dtype=np.int32) - 1 # 初始化為 -1
    label_map[binary_mask == 1] = labels

    # 4. 找出 Mask 的「邊緣地帶」
    # 方法 A: 使用形態學操作找出內縮邊緣
    kernel = np.ones((3, 3), np.uint8)
    eroded_mask = cv2.erode(binary_mask, kernel, iterations=1)
    boundary_region = binary_mask - eroded_mask  # 這裡只剩下 Mask 的輪廓線
    cv2.imwrite('boundary_region.png', boundary_region * 255)
    # 5. 統計邊界上的 Label 分布 (Boundary Voting)
    boundary_labels = label_map[boundary_region == 1]
    
    # 如果邊界很細或沒有像素 (例如只有一個 pixel 的 mask)，fallback 到全部像素投票
    if len(boundary_labels) == 0:
        boundary_labels = labels

    # 計算 Label 0 和 Label 1 在邊界出現的次數
    count_0 = np.sum(boundary_labels == 0) / np.sum(label_map == 0)
    count_1 = np.sum(boundary_labels == 1) / np.sum(label_map == 1)
    # print(count_0, count_1, np.sum(label_map == 0), np.sum(label_map == 1), np.sum(boundary_labels == 0), np.sum(boundary_labels == 1))
    
    # 判斷背景 Label
    # 邏輯：背景通常包圍著文字，所以 Mask 的邊緣大部分會是背景色
    background_label = 0 if count_0 > count_1 else 1
    text_label = 1 - background_label
    
    # 6. 產生最終結果
    # 只有當 (在原始 Mask 內) AND (屬於文字 Cluster) 才設為 255
    final_text_mask = np.zeros_like(sam_mask)
    final_text_mask[(binary_mask == 1) & (label_map == text_label)] = 255
    
    # --- 進階：如果擔心判斷錯誤，可以加入你原本提到的 Pixel 數量檢查 ---
    # 檢查文字區域是否過大 (例如文字佔了 Mask 90% 以上，可能是反白字或判斷錯誤)
    text_pixel_count = np.sum(final_text_mask > 0)
    total_mask_pixel_count = np.sum(binary_mask > 0)
    
    

    return final_text_mask
if __name__ == '__main__':
    cv2.imwrite('test.png', clean_sam_text_segmentation(cv2.imread('final_outputs_epoch_40/mask_predictions/piccollage_006/1_amodal_mask.png', cv2.IMREAD_GRAYSCALE), cv2.imread('final_outputs_epoch_40/mask_predictions_refinement/piccollage_006/original_image.png')))