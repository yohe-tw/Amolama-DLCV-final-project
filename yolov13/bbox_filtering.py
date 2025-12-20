'''
algorithm for filtering bbox:
1. start from the biggest bbox, calculate the iou with the rest of the bboxes
2. if the iou is greater than the threshold, remove the bbox
3. repeat the process until the iou is less than the threshold
4. return the filtered bboxes
'''

import torch
from torchvision import transforms as T


def bbox_iou(box1: torch.Tensor, box2: torch.Tensor) -> float:
    """IoU of two boxes (x1, y1, x2, y2)."""
    x1 = torch.max(box1[0], box2[0])
    y1 = torch.max(box1[1], box2[1])
    x2 = torch.min(box1[2], box2[2])
    y2 = torch.min(box1[3], box2[3])

    inter_w = torch.clamp(x2 - x1, min=0)
    inter_h = torch.clamp(y2 - y1, min=0)
    inter_area = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter_area + 1e-8
    return float((inter_area / union).item())

def sort_bboxes(bboxes: torch.Tensor):
    """Sort boxes by area descending."""
    w, h = bboxes[:, 2] - bboxes[:, 0], bboxes[:, 3] - bboxes[:, 1]
    areas = w * h
    sorted_indices = torch.argsort(areas, descending=True)
    return bboxes[sorted_indices], sorted_indices


def filter_bboxes(
    bboxes: torch.Tensor,
    iou_threshold: float = 0.7,
    image_size: tuple | None = None,
    cover_threshold: float = 0.97,
    confidence_threshold: float = 0.4,
) -> torch.Tensor:
    """
    Start from the biggest box and remove smaller boxes that overlap it over the threshold.
    Also drop boxes that cover more than `cover_threshold` of the whole image.

    Args:
        bboxes: Tensor[N, 4] in xyxy.
        iou_threshold: IoU threshold to suppress smaller boxes.
        image_size: (width, height); if provided, boxes covering > cover_threshold are removed.
        cover_threshold: Area ratio threshold to drop overly large boxes.
    """
    if bboxes.numel() == 0:
        return bboxes

    # Drop boxes that cover too much of the image, if image_size is known
    if image_size is not None:
        img_w, img_h = image_size
        img_area = float(img_w * img_h)
        w = bboxes[:, 2] - bboxes[:, 0]
        h = bboxes[:, 3] - bboxes[:, 1]
        areas = w * h
        keep_mask = areas / img_area < cover_threshold
        bboxes = bboxes[keep_mask]
        if bboxes.numel() == 0:
            return bboxes

    # Sort boxes by area (largest first)
    bboxes_sorted, _ = sort_bboxes(bboxes)

    keep = []
    removed = torch.zeros(len(bboxes_sorted), dtype=torch.bool)

    for i in range(len(bboxes_sorted)):
        iou = 0
        if removed[i]:
            continue
        keep.append(bboxes_sorted[i])

        for j in range(i + 1, len(bboxes_sorted)):
            if removed[j]:
                continue
            iou += bbox_iou(bboxes_sorted[i], bboxes_sorted[j])
            if iou > iou_threshold:
                removed[j] = True
                print("remove the box with too much overlap with the smaller box")
                break

    if not keep:
        return torch.empty((0, 4), device=bboxes.device, dtype=bboxes.dtype)
    return torch.stack(keep)

def filter_bboxes_by_pixelwise_overlap(bbox, image, overlap_threshold, cover_threshold):
    """
    Filter bboxes by pixel-wise overlap.
    Args:
        bbox: Tensor[N, 4] in xyxy.
        image: PIL Image.
        overlap_threshold: pixel-wise overlap threshold to filter bboxes.
        cover_threshold: area ratio threshold to drop overly large boxes.
    Returns:
        filtered_bbox: Tensor[M, 4] in xyxy.
        filtered_mask: Tensor[M, H, W] binary mask of the filtered bboxes.
    """
    if bbox.numel() == 0:
        return bbox
    
    bboxes_sorted, _ = sort_bboxes(bbox)
    keep = []
    
    # Convert image to binary mask (by alpha), compare with smaller bbox area
    image_rgba = image.convert("RGBA")
    image_rgba = T.ToTensor()(image_rgba)  # C x H x W
    image_mask = (image_rgba[-1] > 0)  # Alpha channel as mask
    img_w, img_h = image.size
    img_area = float(img_w * img_h)

    previous_masks = []
    for bbox in torch.flip(bboxes_sorted, dims=[0]):  # Start from smallest bbox
        x1, y1, x2, y2 = map(int, bbox.tolist())
        bbox_area = (x2 - x1) * (y2 - y1)
        if bbox_area / img_area > cover_threshold:
            print(f"remove the box [{x1 / img_w}, {y1 / img_h}, {x2 / img_w}, {y2 / img_h}] that covers too much area of the image")
            continue  # Skip overly large boxes
        # Calculate binary mask for the bbox area (If the pixel is already taken by smaller objects, set mask to 0)
        bbox_mask = torch.zeros((img_h, img_w), dtype=torch.uint8)
        bbox_mask[y1:y2, x1:x2] = image_mask[y1:y2, x1:x2]  # Initial mask from image alpha
        object_area = bbox_mask.sum().item()
        for previous_mask in previous_masks:
            bbox_mask[y1:y2, x1:x2] &= ~previous_mask[y1:y2, x1:x2]  # Update mask to exclude previous objects pixels
        remaining_area = bbox_mask.sum().item()
        if remaining_area / (object_area + 1e-6) < (1 - overlap_threshold):
            print(f"remove the box [{x1 / img_w}, {y1 / img_h}, {x2 / img_w}, {y2 / img_h}] with too much pixel-wise overlap with the smaller box")
            continue  # Too much overlap, skip this bbox
        keep.append(bbox)
        previous_masks.append(bbox_mask)  # Save this mask for future comparisons
    if not keep:
        return torch.empty((0, 4), device=bbox.device, dtype=bbox.dtype), torch.empty((0, img_h, img_w), device=bbox.device, dtype=torch.uint8)
    return torch.stack(keep[::-1]), torch.stack(previous_masks[::-1])  # Return in original order

if __name__ == "__main__":
    # bbox format: [x1, y1, x2, y2]
    bboxes = torch.tensor([[1, 1, 10, 10], [2, 2, 11, 11], [3, 3, 12, 12], [4, 4, 13, 13]], dtype=torch.float32)
    threshold = 0.8
    filtered_bboxes = filter_bboxes(bboxes, iou_threshold=threshold, image_size=(20, 20), confidence_threshold=0.4)
    print("filtered bboxes: ", filtered_bboxes)