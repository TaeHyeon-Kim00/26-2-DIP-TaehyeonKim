import torch
import torch.nn as nn


class GaussianFocalLoss(nn.Module):
    """
    논문 Section III-D, Eq.(6) 구현
    
    Y_tc  : Gaussian soft label  ∈ [0, 1]   (labels)
    Ŷ_tc  : 모델 predicted prob  ∈ [0, 1]   (preds, sigmoid 통과 후)

    positive (Y_tc == 1):
        L = -(1 - Ŷ_tc)^α+  * log(Ŷ_tc)

    negative (otherwise):
        p_m = max(Ŷ_tc - m, 0)
        L = -(1 - Y_tc)^β  * p_m^α-  * log(1 - p_m)

    Parameters
    ----------
    alpha_pos : float   α+,  positive focal factor  (default 2.0)
    alpha_neg : float   α−,  negative focal factor  (default 4.0)
    beta      : float   β,   neighbor compensation  (default 4.0)
    m         : float   hard threshold — easy negatives (Ŷ < m) 완전 무시
                        (default 0.05)
    eps       : float   log 수치 안정성
    """

    def __init__(
        self,
        alpha_pos: float = 2.0,
        alpha_neg: float = 4.0,
        beta:      float = 4.0,
        m:         float = 0.05,
        eps:       float = 1e-6,
    ):
        super().__init__()
        self.alpha_pos = alpha_pos
        self.alpha_neg = alpha_neg
        self.beta      = beta
        self.m         = m
        self.eps       = eps

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : (B, T, C)  — 모델 raw output (sigmoid 적용 전)
        labels : (B, T, C)  — Gaussian soft label ∈ [0, 1]

        Returns
        -------
        loss : scalar
        """
        preds = torch.sigmoid(logits)                      # Ŷ_tc ∈ (0, 1)

        # ── Positive mask: Y_tc == 1 인 위치 ───────────────────
        pos_mask = (labels == 1.0)                         # bool (B, T, C)

        # ── Positive loss ──────────────────────────────────────
        # -(1 - Ŷ)^α+ * log(Ŷ)
        pos_loss = (
            -((1.0 - preds) ** self.alpha_pos)
            * torch.log(preds.clamp(min=self.eps))
        )                                                  # (B, T, C)

        # ── Negative loss ──────────────────────────────────────
        # p_m = max(Ŷ - m, 0)
        p_m = (preds - self.m).clamp(min=0.0)             # easy negative → 0

        # -(1 - Y)^β * p_m^α- * log(1 - p_m)
        neg_loss = (
            -((1.0 - labels) ** self.beta)
            * (p_m ** self.alpha_neg)
            * torch.log((1.0 - p_m).clamp(min=self.eps))
        )                                                  # (B, T, C)

        # ── 합산: pos / neg 위치별 선택 ────────────────────────
        loss = torch.where(pos_mask, pos_loss, neg_loss)  # (B, T, C)

        N = labels.shape[-1]
        return loss.sum() / N