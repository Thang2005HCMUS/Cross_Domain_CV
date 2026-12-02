import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def soft_open(img: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(img))


def soft_skel(img: torch.Tensor, iter_: int = 3) -> torch.Tensor:
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iter_):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class TopologyCLDiceLoss(nn.Module):
    """
    Kết hợp BCE + Dice + Centerline Dice (Skeleton Supervision - Slide 33)
    Giúp giữ tính liên tục hình học của vết nứt mảnh khi chuyển miền.
    """
    def __init__(self, iter_: int = 3, alpha: float = 0.3, smooth: float = 1e-6):
        super().__init__()
        self.iter = iter_
        self.alpha = alpha
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)

        # Standard Dice
        inter = (probs * targets).sum(dim=(1, 2, 3))
        union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice_loss = 1.0 - ((2.0 * inter + self.smooth) / (union + self.smooth)).mean()

        # Skeleton clDice (Topology Preservation)
        skel_pred = soft_skel(probs, self.iter)
        skel_true = soft_skel(targets, self.iter)
        tprec = ((skel_pred * targets).sum(dim=(1, 2, 3)) + self.smooth) / (skel_pred.sum(dim=(1, 2, 3)) + self.smooth)
        tsens = ((skel_true * probs).sum(dim=(1, 2, 3)) + self.smooth) / (skel_true.sum(dim=(1, 2, 3)) + self.smooth)
        cl_dice_loss = 1.0 - (2.0 * tprec * tsens / (tprec + tsens)).mean()

        return (1.0 - self.alpha) * (0.5 * bce_loss + 0.5 * dice_loss) + self.alpha * cl_dice_loss