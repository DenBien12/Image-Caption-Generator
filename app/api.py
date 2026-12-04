import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from inference.caption_generator import CaptionGenerator


ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class CaptionResponse(BaseModel):
    caption: str
    inference_seconds: float
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.environ.setdefault("TORCH_HOME", str(ROOT / ".venv/torch-cache"))
    app.state.generator = CaptionGenerator(
        ROOT / "artifacts/checkpoints/cnn_attention_lstm_finetuned_best.pt",
        beam_width=5,
        length_penalty=0.7,
    )
    app.state.inference_lock = Lock()
    yield


app = FastAPI(title="Image Caption API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ready"}


@app.post("/caption", response_model=CaptionResponse)
def caption(request: Request, file: UploadFile = File(...)):
    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Maximum image size is 10 MB.")

    try:
        with Image.open(BytesIO(contents)) as source:
            if source.width * source.height > 20_000_000:
                raise HTTPException(status_code=413, detail="Maximum image size is 20 megapixels.")
            source.load()
            image = source.copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(status_code=400, detail="Upload a valid image.") from error

    with request.app.state.inference_lock:
        text, elapsed = request.app.state.generator.caption(image)

    return CaptionResponse(
        caption=text,
        inference_seconds=round(elapsed, 4),
        model_version="attention-finetuned-beam5-v1",
    )