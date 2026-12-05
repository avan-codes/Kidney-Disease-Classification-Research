from pathlib import Path
import os
import threading

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from cnnClassifier.pipeline.prediction import PredictionPipeline
from cnnClassifier.utils.common import decodeImage

os.putenv('LANG', 'en_US.UTF-8')
os.putenv('LC_ALL', 'en_US.UTF-8')

app = FastAPI(title="Kidney Disease Classification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMPLATE_PATH = Path("templates/index.html")


class ClientApp:
    def __init__(self):
        self.lock = threading.Lock()
        self.classifier = PredictionPipeline("inputImage.jpg")

    def predict(self, image_b64: str):
        # Thread-safe: each request writes to its own temp file to avoid races.
        import tempfile
        with self.lock:
            fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
            try:
                os.close(fd)
                decodeImage(image_b64, tmp_path)
                self.classifier.filename = tmp_path
                result = self.classifier.predict()
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        return result


clApp = ClientApp()


class ImageRequest(BaseModel):
    image: str


@app.get("/")
def home():
    if TEMPLATE_PATH.exists():
        return FileResponse(str(TEMPLATE_PATH))
    return JSONResponse(
        content={"status": "ok", "message": "Kidney Disease Classification API", "endpoints": ["/train", "/predict"]},
        status_code=200,
    )


@app.get("/train")
@app.post("/train")
def train_route():
    import subprocess
    try:
        subprocess.run(["python3", "main.py"], check=True)
    except FileNotFoundError:
        subprocess.run(["python", "main.py"], check=True)
    return JSONResponse(content={"status": "ok", "message": "Training done successfully!"})


@app.post("/predict")
def predict_route(request: ImageRequest):
    result = clApp.predict(request.image)
    return JSONResponse(content=result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
