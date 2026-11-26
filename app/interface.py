import argparse
import os
from pathlib import Path

import gradio as gr

from inference.caption_generator import CaptionGenerator


def create_demo(checkpoint_path=None):
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("TORCH_HOME", str(root / ".venv/torch-cache"))
    generator = CaptionGenerator(checkpoint_path)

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
    args = parser.parse_args()
    create_demo(args.checkpoint).launch(server_name="127.0.0.1", share=True)
