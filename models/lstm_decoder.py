import torch
from torch import nn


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
                 max_tokens: int = 30) -> torch.Tensor:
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
