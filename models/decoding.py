import math
from collections.abc import Callable

import torch


def validate_decoding(beam_width: int, length_penalty: float) -> None:
    if not isinstance(beam_width, int) or beam_width < 1:
        raise ValueError("beam_width must be a positive integer.")
    if not math.isfinite(length_penalty) or length_penalty < 0:
        raise ValueError("length_penalty must be finite and non-negative.")


@torch.no_grad()
def beam_search(step: Callable, state: tuple[torch.Tensor, torch.Tensor],
                start_id: int, end_id: int, max_tokens: int,
                beam_width: int, length_penalty: float) -> torch.Tensor:
    """Decode one image. State tensors have shape [candidate_count, hidden_size].

    Rank candidates by summed log probability / generated_length ** penalty.
    Generated length includes EOS and excludes the initial start token.
    """
    validate_decoding(beam_width, length_penalty)
    device = state[0].device
    sequences = torch.full((1, 1), start_id, dtype=torch.long, device=device)
    scores = torch.zeros(1, device=device)
    lengths = torch.zeros(1, dtype=torch.long, device=device)
    finished = torch.zeros(1, dtype=torch.bool, device=device)

    for _ in range(max_tokens):
        logits, next_state = step(sequences[:, -1], state)
        log_probabilities = logits.log_softmax(dim=-1)
        # A finished caption has a zero-cost EOS self-loop and a fixed length.
        log_probabilities[finished] = -torch.inf
        log_probabilities[finished, end_id] = 0.0
        candidate_scores = scores.unsqueeze(1) + log_probabilities
        next_lengths = lengths + (~finished).long()
        ranking = candidate_scores / next_lengths.clamp_min(1).pow(length_penalty).unsqueeze(1)
        count = min(beam_width, ranking.numel())
        indices = ranking.flatten().topk(count).indices
        vocab_size = logits.size(-1)
        parents = indices // vocab_size
        next_tokens = indices % vocab_size

        sequences = torch.cat((sequences[parents], next_tokens.unsqueeze(1)), dim=1)
        scores = candidate_scores.flatten()[indices]
        lengths = next_lengths[parents]
        finished = finished[parents] | next_tokens.eq(end_id)
        state = (next_state[0][parents], next_state[1][parents])
        if finished.all():
            break

    ranking = scores / lengths.clamp_min(1).pow(length_penalty)
    return sequences[ranking.argmax()]
