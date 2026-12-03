import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from models.decoding import beam_search, validate_decoding


class AdditiveAttention(nn.Module):
    """Learn a distribution over image regions for the current decoder state."""

    def __init__(self, feature_size: int = 512, hidden_size: int = 256,
                 attention_size: int = 256):
        super().__init__()
        self.feature_projection = nn.Linear(feature_size, attention_size)
        self.hidden_projection = nn.Linear(hidden_size, attention_size)
        self.score = nn.Linear(attention_size, 1)

    def forward(self, features: torch.Tensor, projected_features: torch.Tensor,
                hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        energy = (projected_features + self.hidden_projection(hidden).unsqueeze(1)).tanh()
        weights = self.score(energy).squeeze(-1).softmax(dim=1)
        context = (features * weights.unsqueeze(-1)).sum(dim=1)
        return context, weights


class AttentionLSTMDecoder(nn.Module):
    """Condition each next-token prediction on an attended image context."""

    def __init__(self, vocab_size: int, pad_id: int, feature_size: int = 512,
                 embedding_size: int = 256, hidden_size: int = 256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=pad_id)
        self.init_hidden = nn.Linear(feature_size, hidden_size)
        self.init_cell = nn.Linear(feature_size, hidden_size)
        self.attention = AdditiveAttention(feature_size, hidden_size)
        self.lstm = nn.LSTMCell(embedding_size + feature_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def initial_state(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = features.mean(dim=1)
        return self.init_hidden(pooled).tanh(), self.init_cell(pooled).tanh()

    def step(self, features, projected_features, embedding, state):
        context, weights = self.attention(features, projected_features, state[0])
        state = self.lstm(torch.cat((embedding, context), dim=-1), state)
        return self.output(state[0]), state, weights

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        state = self.initial_state(features)
        embeddings = self.embedding(tokens)
        projected_features = self.attention.feature_projection(features)
        outputs = []
        for embedding in embeddings.unbind(dim=1):
            logits, state, _ = self.step(features, projected_features, embedding, state)
            outputs.append(logits)
        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def generate(self, features: torch.Tensor, start_id: int, end_id: int,
                 max_tokens: int = 30, beam_width: int = 1,
                 length_penalty: float = 0.7) -> torch.Tensor:
        validate_decoding(beam_width, length_penalty)
        if beam_width > 1:
            return self.generate_beam(features, start_id, end_id, max_tokens,
                                      beam_width, length_penalty)
        state = self.initial_state(features)
        projected_features = self.attention.feature_projection(features)
        tokens = torch.full((features.size(0),), start_id, device=features.device)
        finished = torch.zeros_like(tokens, dtype=torch.bool)
        predictions = [tokens]
        for _ in range(max_tokens):
            logits, state, _ = self.step(
                features, projected_features, self.embedding(tokens), state)
            tokens = logits.argmax(dim=-1).masked_fill(finished, end_id)
            predictions.append(tokens)
            finished |= tokens.eq(end_id)
            if finished.all():
                break
        return torch.stack(predictions, dim=1)

    def generate_beam(self, features, start_id, end_id, max_tokens, beam_width, length_penalty):
        predictions = []
        for image_features in features:
            image_features = image_features.unsqueeze(0)
            projected = self.attention.feature_projection(image_features)

            def step(tokens, state):
                count = tokens.size(0)
                logits, next_state, _ = self.step(
                    image_features.expand(count, -1, -1), projected.expand(count, -1, -1),
                    self.embedding(tokens), state)
                return logits, next_state

            predictions.append(beam_search(step, self.initial_state(image_features),
                                           start_id, end_id, max_tokens,
                                           beam_width, length_penalty))
        if not predictions:
            return torch.empty((0, 1), dtype=torch.long, device=features.device)
        return pad_sequence(predictions, batch_first=True, padding_value=end_id)
