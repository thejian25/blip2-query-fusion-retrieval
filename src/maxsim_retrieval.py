"""Minimal public demo of Query ↔ multi-vector Fusion Max-Sim retrieval."""

from __future__ import annotations
import torch
import torch.nn.functional as F


def maxsim_scores(
    query_features: torch.Tensor,
    fusion_features: torch.Tensor,
) -> torch.Tensor:
    """
    Args:
        query_features: [B, D]
        fusion_features: [N, Q, D]

    Returns:
        scores: [B, N]
    """
    if query_features.ndim != 2:
        raise ValueError("query_features must have shape [B, D]")
    if fusion_features.ndim != 3:
        raise ValueError("fusion_features must have shape [N, Q, D]")
    if query_features.shape[-1] != fusion_features.shape[-1]:
        raise ValueError("Embedding dimensions must match.")

    query_features = F.normalize(query_features, dim=-1)
    fusion_features = F.normalize(fusion_features, dim=-1)

    # [B, N, Q]
    token_scores = torch.einsum("bd,nqd->bnq", query_features, fusion_features)

    # late-interaction: keep the best aligned fusion token
    scores = token_scores.max(dim=-1).values
    return scores


def demo() -> None:
    torch.manual_seed(42)
    query = torch.randn(2, 256)
    fusion = torch.randn(5, 32, 256)
    scores = maxsim_scores(query, fusion)

    print("score matrix:", scores.shape)
    print("top candidate:", scores.argmax(dim=-1).tolist())


if __name__ == "__main__":
    demo()
