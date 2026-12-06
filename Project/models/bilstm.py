"""
bilstm.py
=========
Sequence 모델: Bidirectional LSTM.
"""

import torch.nn as nn


class BiLSTM(nn.Module):
    """
    Bidirectional LSTM.

    Input  : (B, T, input_dim)
    Output : (B, T, hidden_dim * 2)
    """
    def __init__(self, input_dim, hidden_dim=256, num_layers=2, dropout=True, dropout_p=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size    = input_dim,
            hidden_size   = hidden_dim,
            num_layers    = num_layers,
            batch_first   = True,
            bidirectional = True,
        )
        self.dropout = nn.Dropout(dropout_p) if dropout else nn.Identity()
        self.out_dim = hidden_dim * 2
        print(f"✓ Sequence: Bi-LSTM  hidden={hidden_dim}, layers={num_layers}"
              f"  dropout={'ON' if dropout else 'OFF'}({dropout_p})"
              f"  →  out={self.out_dim}")

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.dropout(out)   # (B, T, hidden_dim * 2)


class IdentitySeqModel(nn.Module):
    """
    Ablation: Main BiLSTM 대체용 pass-through (use_temporal=False).

    Input  : (B, T, input_dim)
    Output : (B, T, input_dim)  (변형 없이 그대로 반환)
    """
    def __init__(self, input_dim):
        super().__init__()
        self.out_dim = input_dim
        print(f"✓ Sequence: Identity (ablation: use_temporal=False)  →  out={self.out_dim}")

    def forward(self, x):
        return x
