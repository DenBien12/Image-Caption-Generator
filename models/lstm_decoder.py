import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from models.decoding import beam_search, validate_decoding


class LSTMDecoder(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, feature_size: int = 512,
                 embedding_size: int = 256, hidden_size: int = 256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=pad_id)
        self.init_hidden = nn.Linear(feature_size, hidden_size)
        self.init_cell = nn.Linear(feature_size, hidden_size)
        self.lstm = nn.LSTM(embedding_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def initial_state(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.init_hidden(features).tanh().unsqueeze(0)
        cell = self.init_cell(features).tanh().unsqueeze(0)
        return hidden, cell

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        embeddings = self.embedding(tokens)
        outputs, _ = self.lstm(embeddings, self.initial_state(features))
        return self.output(outputs)

    @torch.no_grad()
    def generate(self, features: torch.Tensor, start_id: int, end_id: int,
                 max_tokens: int = 30, beam_width: int = 1,
                 length_penalty: float = 0.7) -> torch.Tensor:
        validate_decoding(beam_width, length_penalty)
        if beam_width > 1:
            return self.generate_beam(features, start_id, end_id, max_tokens,
                                      beam_width, length_penalty)
        state = self.initial_state(features)
        tokens = torch.full((features.size(0), 1), start_id, device=features.device)
        finished = torch.zeros_like(tokens, dtype=torch.bool)
        predictions = [tokens]

        for _ in range(max_tokens):
            outputs, state = self.lstm(self.embedding(tokens), state)
            next_tokens = self.output(outputs).argmax(dim=-1)
            tokens = next_tokens.masked_fill(finished, end_id)
            predictions.append(tokens)
            finished |= tokens.eq(end_id)
            if finished.all():
                break

        return torch.cat(predictions, dim=1)

    def generate_beam(self, features, start_id, end_id, max_tokens, beam_width, length_penalty):
        def step(tokens, state):
            embeddings = self.embedding(tokens).unsqueeze(1)
            outputs, next_state = self.lstm(
                embeddings, (state[0].unsqueeze(0), state[1].unsqueeze(0)))
            return self.output(outputs[:, 0]), (next_state[0][0], next_state[1][0])

        predictions = []
        for image_features in features:
            image_features = image_features.unsqueeze(0)
            hidden, cell = self.initial_state(image_features)
            predictions.append(beam_search(step, (hidden[0], cell[0]), start_id, end_id,
                                           max_tokens, beam_width, length_penalty))
        if not predictions:
            return torch.empty((0, 1), dtype=torch.long, device=features.device)
        return pad_sequence(predictions, batch_first=True, padding_value=end_id)
