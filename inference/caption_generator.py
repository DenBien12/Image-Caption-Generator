from pathlib import Path
from time import perf_counter

import torch
from PIL import Image, ImageOps
from torchvision.models import ResNet18_Weights

from data_processing.vocabulary import Vocabulary
from models import build_models
from models.decoding import validate_decoding


class CaptionGenerator:
    """Load the CNN–LSTM once and reuse it for uploaded images."""

    def __init__(self, checkpoint_path: str | Path | None = None,
                 beam_width: int = 1, length_penalty: float = 0.7):
        validate_decoding(beam_width, length_penalty)
        self.beam_width = beam_width
        self.length_penalty = length_penalty
        root = Path(__file__).resolve().parents[1]
        checkpoint_path = checkpoint_path or root / "artifacts/checkpoints/cnn_attention_lstm_finetuned_best.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))

        self.vocab = Vocabulary(checkpoint["word_to_id"])
        weights = ResNet18_Weights[checkpoint["encoder_weights"]]
        self.transform = weights.transforms()
        self.encoder, self.decoder = build_models(
            self.vocab, weights, checkpoint.get("model_type", "cnn_lstm"))
        if "encoder_state_dict" in checkpoint:
            self.encoder.load_state_dict(checkpoint["encoder_state_dict"])
        self.encoder = self.encoder.to(self.device).eval()
        self.decoder = self.decoder.to(self.device)
        self.decoder.load_state_dict(checkpoint["decoder_state_dict"])
        self.decoder.eval()

        # Initialize model kernels before measuring an uploaded image.
        self.caption(Image.new("RGB", (224, 224)))

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def caption(self, image: Image.Image) -> tuple[str, float]:
        self.synchronize()
        started = perf_counter()
        image = ImageOps.exif_transpose(image).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        features = self.encoder(tensor)
        tokens = self.decoder.generate(features, self.vocab.start_id, self.vocab.end_id,
                                       beam_width=self.beam_width, length_penalty=self.length_penalty)
        caption = self.vocab.decode(tokens[0].cpu().tolist())
        self.synchronize()
        return caption, perf_counter() - started
