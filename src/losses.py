"""Tuần 7: các hàm mất mát cho dữ liệu mất cân bằng nhãn."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_weights(counts, mode="inv_pow", power=0.5, beta=0.999):
    """counts: số mẫu mỗi lớp trong tập train.
    inv_pow  : w_c = (N / (K * n_c)) ** power          (power=0 -> không trọng số, 1 -> nghịch đảo tần suất)
    effective: w_c ~ (1 - beta) / (1 - beta ** n_c)     (class-balanced, Cui et al. 2019), chuẩn hóa để trung bình = 1
    """
    counts = np.maximum(np.asarray(counts, dtype=np.float64), 1.0)
    if mode == "inv_pow":
        w = (counts.sum() / (len(counts) * counts)) ** power
    elif mode == "effective":
        w = (1.0 - beta) / (1.0 - beta ** counts)
        w = w / w.sum() * len(counts)
    else:
        raise ValueError(mode)
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Focal loss: giảm trọng số của mẫu đã dự đoán đúng chắc chắn, tập trung vào mẫu khó. gamma=0 -> cross-entropy."""

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=1)
        logpt = logp.gather(1, target[:, None]).squeeze(1)
        loss = -((1.0 - logpt.exp()) ** self.gamma) * logpt
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()
