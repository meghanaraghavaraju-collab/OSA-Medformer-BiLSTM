import torch
import torch.nn as nn
from medformer import Medformer
from bilstm import BiLSTM


class OSA_Model(nn.Module):
    """MedFormer + BiLSTM hybrid classifier with attention pooling and logits output."""

    def __init__(
        self,
        input_features: int = 55,
        d_model: int = 64,
        nhead: int = 4,
        transformer_layers: int = 2,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.input_features = input_features

        self.medformer = Medformer(
            input_features=input_features,
            d_model=d_model,
            nhead=nhead,
            num_layers=transformer_layers,
            dropout=dropout,
        )

        self.bilstm = BiLSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            dropout=dropout,
        )

        bilstm_out_dim = lstm_hidden * 2
        self.attention_pool = nn.Sequential(
            nn.Linear(bilstm_out_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(bilstm_out_dim),
            nn.Dropout(dropout),
            nn.Linear(bilstm_out_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (batch_size, 1)."""
        x = self.medformer(x)
        x = self.bilstm(x)

        attn_scores = self.attention_pool(x)
        attn_weights = torch.softmax(attn_scores, dim=1)
        pooled = torch.sum(x * attn_weights, dim=1)

        logits = self.classifier(pooled)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return OSA positive-class probabilities in [0, 1]."""
        return torch.sigmoid(self.forward(x))
