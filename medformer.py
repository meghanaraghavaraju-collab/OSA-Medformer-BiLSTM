import torch
import torch.nn as nn


class Medformer(nn.Module):
    """Lightweight multi-granularity MedFormer encoder for tabular multimodal PSG features."""

    def __init__(
        self,
        input_features: int = 55,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_features = input_features
        self.d_model = d_model

        self.feature_projection = nn.Linear(1, d_model)
        self.feature_embedding = nn.Parameter(
            torch.randn(1, input_features, d_model) * 0.02
        )
        self.embed_norm = nn.LayerNorm(d_model)
        self.embed_dropout = nn.Dropout(dropout)

        # Multi-granularity local convolutions (scales 1, 3, 5) preserving feature sequence length
        branch_dim = d_model // 4
        rem_dim = d_model - (2 * branch_dim)
        self.granularity_1 = nn.Conv1d(d_model, branch_dim, kernel_size=1)
        self.granularity_3 = nn.Conv1d(d_model, branch_dim, kernel_size=3, padding=1)
        self.granularity_5 = nn.Conv1d(d_model, rem_dim, kernel_size=5, padding=2)
        self.granularity_fuse = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.granularity_norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.input_features:
            raise ValueError(
                f"Expected {self.input_features} input features, got {x.shape[1]}"
            )

        tokens = self.feature_projection(x.unsqueeze(-1)) + self.feature_embedding
        tokens = self.embed_dropout(self.embed_norm(tokens))

        # Multi-granularity feature interaction with residual connection
        seq_c = tokens.transpose(1, 2)
        multi = torch.cat(
            [
                self.granularity_1(seq_c),
                self.granularity_3(seq_c),
                self.granularity_5(seq_c),
            ],
            dim=1,
        )
        fused = self.granularity_fuse(multi).transpose(1, 2)
        tokens = self.granularity_norm(tokens + fused)

        encoded = self.transformer(tokens)
        return self.out_norm(encoded)
