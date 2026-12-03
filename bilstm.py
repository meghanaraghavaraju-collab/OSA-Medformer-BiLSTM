import torch
import torch.nn as nn


class BiLSTM(nn.Module):
    """Bidirectional LSTM sequence block with layer normalization and dropout."""

    def __init__(
        self,
        input_size: int = 64,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.dropout(self.norm(out))
