import torch
import torch.nn as nn
import torch.nn.functional as F

class SAMLoss(nn.Module):
    """
    SAM finetune loss module.

    Args:
        mask_bce_weight (float): weight for BCE mask loss.
        dice_weight (float): weight for Dice loss.
        iou_weight (float): weight for IoU regression loss (only if pred_ious provided).
        use_soft_selection (bool): if True, use soft weighted combination of M candidates
                                   (differentiable). If False, pick argmax by score.
        soft_temp (float): temperature used when computing softmax weights in soft selection.
        eps (float): numerical epsilon.
    """
    def __init__(self,
                 mask_bce_weight: float = 1.0,
                 dice_weight: float = 1.0,
                 iou_weight: float = 1.0,
                 use_soft_selection: bool = False,
                 soft_temp: float = 1.0,
                 eps: float = 1e-6):
        super().__init__()
        self.mask_bce_weight = mask_bce_weight
        self.dice_weight = dice_weight
        self.iou_weight = iou_weight
        self.use_soft_selection = use_soft_selection
        self.soft_temp = soft_temp
        self.eps = eps

    def _soft_iou(self, pred_prob, gt):
        # pred_prob, gt: (N, H, W)
        inter = (pred_prob * gt).flatten(1).sum(-1)
        union = (pred_prob + gt - pred_prob * gt).flatten(1).sum(-1)
        return (inter + self.eps) / (union + self.eps)

    def _dice_loss(self, pred_prob, gt):
        # pred_prob, gt: (N, H, W)
        num = 2.0 * (pred_prob * gt).flatten(1).sum(-1)
        den = pred_prob.flatten(1).sum(-1) + gt.flatten(1).sum(-1)
        dice = (num + self.eps) / (den + self.eps)
        return 1.0 - dice  # (N,)

    def forward(self, pred_masks: torch.Tensor, gt_masks: torch.Tensor, pred_ious: torch.Tensor = None):
        """
        Args:
            pred_masks: Tensor [B, P, M, H, W] - logits or probabilities
            gt_masks:   Tensor [B, P, 1, H, W] or [B, P, H, W] - binary {0,1} or float
            pred_ious:  Tensor [B, P, M] or None - predicted quality scores (optionally supervised)

        Returns:
            dict with keys:
              - loss_mask_bce
              - loss_mask_dice
              - loss_iou
              - loss_total
        """
        device = pred_masks.device
        B, P, M, H, W = pred_masks.shape

        # Normalize gt shape -> (B, P, H, W)
        if gt_masks.ndim == 5 and gt_masks.shape[2] == 1:
            gt = gt_masks.squeeze(2).to(device).float()
        elif gt_masks.ndim == 4:
            gt = gt_masks.to(device).float()
        else:
            raise ValueError("gt_masks should be [B,P,1,H,W] or [B,P,H,W]")

        # Determine if pred_masks are logits or probabilities
        is_prob = (pred_masks.min() >= 0.0) and (pred_masks.max() <= 1.0)
        if is_prob:
            pred_prob = pred_masks.float()
            pred_logits = None
        else:
            pred_logits = pred_masks.float()
            pred_prob = torch.sigmoid(pred_logits)

        # Build score tensor used for selecting best candidate per (B,P)
        if pred_ious is not None:
            # Use the provided predicted IoU/quality head
            # detach selection so argmax doesn't backprop through selection step
            scores = pred_ious.detach().to(device)  # (B,P,M)
        else:
            # Compute soft IoU between every candidate and GT, used as scores
            # pred_prob_flat: (B, P*M, H, W)
            pred_prob_flat = pred_prob.view(B, P * M, H, W)
            gt_rep = gt.unsqueeze(2).repeat(1, 1, M, 1, 1).view(B, P * M, H, W)
            inter = (pred_prob_flat * gt_rep).flatten(2).sum(-1)   # (B, P*M)
            union = (pred_prob_flat + gt_rep - pred_prob_flat * gt_rep).flatten(2).sum(-1)
            iou_flat = (inter + self.eps) / (union + self.eps)
            scores = iou_flat.view(B, P, M)

        # Selection: soft or hard
        batch_idx = torch.arange(B, device=device)[:, None]  # (B,1)
        prompt_idx = torch.arange(P, device=device)[None, :]  # (1,P)

        if self.use_soft_selection:
            # soft weights over M candidates per (B,P)
            weights = F.softmax(scores / (self.soft_temp + 1e-12), dim=-1)  # (B,P,M)
            # produce soft-aggregated probability per prompt: (B,P,H,W)
            # expand weights to [B,P,M,1,1] to multiply pred_prob [B,P,M,H,W]
            weights_e = weights.unsqueeze(-1).unsqueeze(-1)
            soft_pred_prob = (pred_prob * weights_e).sum(dim=2)  # (B,P,H,W)
            # flatten for loss
            N = B * P
            pred_prob_flat = soft_pred_prob.view(N, H, W)
            gt_flat = gt.view(N, H, W)
            # BCE: if logits exist we need to compute logits of soft combination (not exact)
            # we fallback to BCE on probs (numerically stable enough)
            bce_loss_per_inst = F.binary_cross_entropy(pred_prob_flat.clamp(self.eps, 1 - self.eps),
                                                       gt_flat, reduction='none').flatten(1).mean(-1)
            dice_per_inst = self._dice_loss(pred_prob_flat, gt_flat)  # (N,)
            # IoU target for supervising quality head (we can compute it from soft_pred_prob)
            iou_target = self._soft_iou(pred_prob_flat, gt_flat)
            # predicted score per prompt if pred_ious available: weighted sum
            if pred_ious is not None:
                pred_score_sel = (pred_ious * weights).sum(dim=2).view(N)  # (N,)
                iou_loss = F.l1_loss(pred_score_sel, iou_target, reduction='mean')
            else:
                iou_loss = torch.tensor(0.0, device=device)
        else:
            # hard argmax selection per (B,P)
            best_idx = scores.argmax(dim=-1)  # (B,P)
            # gather selected probs/logits
            selected_probs = pred_prob[batch_idx, prompt_idx, best_idx]  # (B,P,H,W)
            selected_logits = None
            if pred_logits is not None:
                selected_logits = pred_logits[batch_idx, prompt_idx, best_idx]  # (B,P,H,W)
            selected_scores = scores[batch_idx, prompt_idx, best_idx]  # (B,P)

            N = B * P
            pred_prob_flat = selected_probs.view(N, H, W)
            gt_flat = gt.view(N, H, W)

            # BCE: if logits available, use BCEWithLogits for numerical stability
            if selected_logits is not None:
                selected_logits_flat = selected_logits.view(N, H, W)
                bce_per_inst = F.binary_cross_entropy_with_logits(selected_logits_flat, gt_flat, reduction='none')
                bce_loss_per_inst = bce_per_inst.flatten(1).mean(-1)  # (N,)
            else:
                bce_loss_per_inst = F.binary_cross_entropy(pred_prob_flat.clamp(self.eps, 1 - self.eps),
                                                           gt_flat, reduction='none').flatten(1).mean(-1)

            dice_per_inst = self._dice_loss(pred_prob_flat, gt_flat)  # (N,)

            # IoU target & loss
            iou_target = self._soft_iou(pred_prob_flat, gt_flat)  # (N,)
            if pred_ious is not None:
                pred_scores_flat = selected_scores.view(N)
                iou_loss = F.l1_loss(pred_scores_flat, iou_target, reduction='mean')
            else:
                iou_loss = torch.tensor(0.0, device=device)

        # aggregate
        mask_bce = bce_loss_per_inst.mean()
        mask_dice = dice_per_inst.mean()
        total_loss = mask_bce * self.mask_bce_weight + mask_dice * self.dice_weight + iou_loss * self.iou_weight

        return {
            "loss_mask_bce": mask_bce,
            "loss_mask_dice": mask_dice,
            "loss_iou": iou_loss,
            "loss_total": total_loss
        }
