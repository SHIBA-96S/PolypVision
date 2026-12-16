import torch
import torch.nn as nn

def dice_coeff(pred, target, smooth=1e-5, threshold=0.5):
    """
    Computes hard Dice coefficient for binary segmentation evaluation.
    """
    if pred.is_floating_point():
        probs = torch.sigmoid(pred) if (pred.min() < 0 or pred.max() > 1) else pred
        preds_bin = (probs > threshold).float()
    else:
        preds_bin = pred.float()
        
    targets_bin = target.float()
    
    intersection = (preds_bin * targets_bin).sum(dim=(1, 2, 3))
    total = preds_bin.sum(dim=(1, 2, 3)) + targets_bin.sum(dim=(1, 2, 3))
    
    dice = (2.0 * intersection + smooth) / (total + smooth)
    return dice.mean().item()

def iou_score(pred, target, smooth=1e-5, threshold=0.5):
    """
    Computes Intersection over Union (Jaccard Index).
    """
    if pred.is_floating_point():
        probs = torch.sigmoid(pred) if (pred.min() < 0 or pred.max() > 1) else pred
        preds_bin = (probs > threshold).float()
    else:
        preds_bin = pred.float()
        
    targets_bin = target.float()
    
    intersection = (preds_bin * targets_bin).sum(dim=(1, 2, 3))
    union = preds_bin.sum(dim=(1, 2, 3)) + targets_bin.sum(dim=(1, 2, 3)) - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    return iou.mean().item()

class BCEDiceLoss(nn.Module):
    """
    Combined Binary Cross-Entropy and Soft Dice Loss.
    """
    def __init__(self, weight_bce=0.5, weight_dice=0.5, smooth=1e-5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice
        self.smooth = smooth

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        
        probs = torch.sigmoid(logits)
        targets_f = targets.float()
        
        dims = (1, 2, 3)
        intersection = (probs * targets_f).sum(dim=dims)
        cardinality = (probs.pow(2) + targets_f.pow(2)).sum(dim=dims)
        
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (cardinality + self.smooth)).mean()
        
        return self.weight_bce * bce_loss + self.weight_dice * dice_loss
