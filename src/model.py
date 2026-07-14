"""
model.py — MLP classifier definition.

Architecture
------------
Input  →  Linear(63, 128)  →  ReLU  →  Dropout(0.3)
       →  Linear(128, 64)  →  ReLU  →  Dropout(0.3)
       →  Linear(64, 24)   →  output logits

The final layer returns raw logits (no softmax).  During training we
use CrossEntropyLoss which applies log-softmax internally.  During
inference we apply softmax ourselves to get confidence probabilities.

Why this size?
--------------
The input is only 63 numbers (21 landmarks × 3 coords).  A small MLP
trains quickly and generalises well for this task.  Larger networks
tend to overfit given the modest dataset sizes typical for personal
hand-sign projects.
"""

import torch
import torch.nn as nn
from preprocessing import FEATURE_DIM, NUM_CLASSES


class SignClassifier(nn.Module):
    """Simple 3-layer MLP for ASL letter classification."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden1: int = 128,
        hidden2: int = 64,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.net = nn.Sequential(
            # Layer 1
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Layer 2
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Output layer — raw logits, no activation here
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor of shape (batch_size, 63)

        Returns
        -------
        torch.Tensor of shape (batch_size, num_classes) — raw logits.
        """
        return self.net(x)
