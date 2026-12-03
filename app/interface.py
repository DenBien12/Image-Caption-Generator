import argparse
import os
from pathlib import Path

import gradio as gr

from inference.caption_generator import CaptionGenerator


def create_demo(checkpoint_path=None, beam_width=1, length_penalty=0.7):
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("TORCH_HOME", str(root / ".venv/torch-cache"))
    generator = CaptionGenerator(checkpoint_path, beam_width=beam_width, length_penalty=length_penalty)

    def caption_image(image):
        if image is None:
            raise gr.Error("Upload an image first.")
        caption, elapsed = generator.caption(image)
        return caption, round(elapsed, 4)

    demo = gr.Interface(
        fn=caption_image,
        inputs=gr.Image(type="pil", label="Upload an image", sources=["upload"]),
        outputs=[gr.Textbox(label="Caption"), gr.Number(label="Inference time (seconds)")],
        title="Image Caption Generator",
        description="Upload an image to generate a caption.",
        api_name="caption",
    )
    demo.queue(default_concurrency_limit=1)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the image caption upload app.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--beam-width", type=int, default=1)
    parser.add_argument("--length-penalty", type=float, default=0.7)
    args = parser.parse_args()
    create_demo(args.checkpoint, args.beam_width, args.length_penalty).launch(
        server_name="127.0.0.1", share=True)
