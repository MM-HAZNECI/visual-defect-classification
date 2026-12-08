import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from predict import load_model_bundle, predict_images


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model_bundle = load_model_bundle()
    except FileNotFoundError:
        app.state.model_bundle = None
    yield


app = FastAPI(
    title="Visual Defect Classification API",
    version="0.1.0",
    lifespan=lifespan,
)

WEB_DIR = Path(__file__).resolve().parent / "web"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


def get_model_bundle(request: Request):
    return getattr(request.app.state, "model_bundle", None)


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model_loaded": get_model_bundle(request) is not None}


@app.post("/predict")
def predict(request: Request, files: Annotated[list[UploadFile], File()]) -> dict:
    model_bundle = get_model_bundle(request)
    if model_bundle is None:
        raise HTTPException(status_code=503, detail="Model yüklü değil.")

    with tempfile.TemporaryDirectory() as temp_dir:
        image_paths = []
        for index, upload in enumerate(files):
            temp_path = Path(temp_dir) / f"upload_{index}"
            temp_path.write_bytes(upload.file.read())
            image_paths.append(temp_path)

        results = predict_images(image_paths, model_bundle)

        for upload, result in zip(files, results):
            result["filename"] = upload.filename
            if result["status"] == "error":
                result["error"] = (
                    "Görüntü dosyası okunamadı veya geçerli bir görüntü değil."
                )

    succeeded = sum(result["status"] == "success" for result in results)
    return {
        "total": len(results),
        "succeeded": succeeded,
        "failed": len(results) - succeeded,
        "results": results,
    }
