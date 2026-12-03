import torch
from PIL import Image

from models.decoding import validate_decoding


class BLIPCaptioner:
    """Run pretrained BLIP using its own image processor and text tokenizer."""

    model_id = "Salesforce/blip-image-captioning-base"

    def __init__(self, device: torch.device):
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.device = device
        self.processor = BlipProcessor.from_pretrained(self.model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(self.model_id)
        self.model = self.model.to(device).eval()
        self.model.requires_grad_(False)
        self.revision = getattr(self.model.config, "_commit_hash", None)

    @torch.inference_mode()
    def caption(self, image: Image.Image, beam_width: int = 1,
                length_penalty: float = 0.7) -> str:
        validate_decoding(beam_width, length_penalty)
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = inputs.to(self.device)
        options = {"length_penalty": length_penalty} if beam_width > 1 else {}
        tokens = self.model.generate(**inputs, max_new_tokens=30, num_beams=beam_width,
                                     do_sample=False, **options)
        return self.processor.decode(tokens[0].cpu().tolist(), skip_special_tokens=True).strip()
