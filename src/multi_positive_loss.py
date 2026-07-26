"""Simplified multi-positive contrastive objective for demonstration."""

from __future__ import annotations
import torch
import torch.nn.functional as F


def multi_positive_nce(
    logits: torch.Tensor,
    query_image_ids: torch.Tensor,
    candidate_image_ids: torch.Tensor,
) -> torch.Tensor:
    """
    logits: [B, N]
    query_image_ids: [B]
    candidate_image_ids: [N]

    Multiple candidates can share the same image_id and are therefore positives.
    """
    positive_mask = (
        query_image_ids[:, None].to(candidate_image_ids.device)
        == candidate_image_ids[None, :]
    ).float()

    positives_per_row = positive_mask.sum(dim=-1, keepdim=True)
    if torch.any(positives_per_row == 0):
        raise ValueError("Every query needs at least one positive candidate.")

    targets = positive_mask / positives_per_row
    log_probs = F.log_softmax(logits, dim=-1)
    return -(targets * log_probs).sum(dim=-1).mean()
