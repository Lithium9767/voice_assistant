"""Beam decoding for the course GRU. The decoder callback returns log probabilities."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor


@torch.inference_mode()
def beam_decode(
    step: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]],
    initial_hidden: Tensor,
    *,
    beam_width: int = 3,
    repetition_penalty: float = 1.18,
    max_tokens: int = 10,
    cancelled: Callable[[], bool] = lambda: False,
) -> list[int]:
    """Decode a single input, batching the live hypotheses at each GRU step.

    A previously generated word costs an extra log(repetition_penalty). Completed
    and live replies are compared with the same GNMT-style length normalization.
    PAD=0 and SOS=1 cannot be spoken. EOS=2 ends a reply and is never returned.
    """
    if beam_width < 1 or max_tokens < 1:
        raise ValueError("beam_width and max_tokens must be positive")
    if not math.isfinite(repetition_penalty) or repetition_penalty < 1:
        raise ValueError("repetition_penalty must be finite and at least 1")
    pad, sos, eos = 0, 1, 2
    hidden = initial_hidden
    sequences = torch.full((1, 1), sos, device=hidden.device, dtype=torch.long)
    scores = torch.zeros(1, device=hidden.device)
    best_reply: list[int] = []
    best_score = -math.inf
    max_normalizer = ((5 + max_tokens) / 6) ** 0.6
    repeat_cost = math.log(repetition_penalty)

    for length in range(1, max_tokens + 1):
        if cancelled():
            return []
        log_probs, next_hidden = step(sequences[:, -1].unsqueeze(0), hidden)
        candidates = log_probs.float() + scores[:, None]
        if repeat_cost and length > 1:
            seen = sequences[:, 1:]
            candidates.scatter_(1, seen, candidates.gather(1, seen) - repeat_cost)
        normalizer = ((5 + length) / 6) ** 0.6
        if length > 1:
            end_score, end_row = candidates[:, eos].max(dim=0)
            rank = end_score.item() / normalizer
            if rank > best_score:
                best_score = rank
                best_reply = sequences[end_row, 1:].tolist()

        candidates[:, [pad, sos, eos]] = -math.inf
        flat = candidates.flatten()
        scores, indices = flat.topk(min(beam_width, flat.numel()))
        valid = scores.isfinite()
        scores, indices = scores[valid], indices[valid]
        if not scores.numel():
            break
        vocab_size = candidates.size(1)
        parents = indices // vocab_size
        words = indices % vocab_size
        sequences = torch.cat((sequences[parents], words[:, None]), dim=1)
        hidden = next_hidden.index_select(1, parents)
        # Future log probabilities and repeat penalties can only reduce a raw score.
        if scores[0].item() / max_normalizer <= best_score:
            break
        if length == max_tokens:
            best_reply = sequences[0, 1:].tolist()
    return [] if cancelled() else best_reply
