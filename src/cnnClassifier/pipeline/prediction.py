import os
import json
from pathlib import Path
from PIL import Image
import numpy as np
import torch

from cnnClassifier.utils.common import decodeImage

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class PredictionPipeline:
    def __init__(self, filename, model_path=None, class_indices_path=None):
        self.filename = filename
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path or os.path.join("artifacts", "training", "vgg16_model.pth")
        self.class_indices_path = class_indices_path or os.path.join("artifacts", "training", "vgg16_class_indices.json")
        self.model = self._load_model()
        self.class_indices = self._load_class_indices()
        self.idx_to_label = (
            {v: k for k, v in self.class_indices.items()}
            if self.class_indices
            else {0: "Non-Stone", 1: "Stone"}
        )

    def _load_model(self):
        model_path = self.model_path
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                "Trained model not found at: " + model_path + ". Run training first."
            )
        return torch.load(model_path, weights_only=False).to(self.device).eval()

    def _load_class_indices(self):
        try:
            with open(self.class_indices_path, "r") as f:
                return json.load(f)
        except Exception:
            return None

    def preprocess_image(self, imagename):
        img = Image.open(imagename).convert("RGB")
        img = img.resize((224, 224), Image.BILINEAR)
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = arr.transpose(2, 0, 1)
        tensor = torch.from_numpy(arr)
        m = torch.tensor(MEAN, dtype=tensor.dtype).view(3, 1, 1)
        s = torch.tensor(STD, dtype=tensor.dtype).view(3, 1, 1)
        tensor = (tensor - m) / s
        return tensor.unsqueeze(0).to(self.device)

    def predict(self):
        test_image = self.preprocess_image(self.filename)
        with torch.no_grad():
            outputs = self.model(test_image)
            predicted_index = int(outputs.argmax(1).item())
        prediction = self.idx_to_label.get(predicted_index, "class_" + str(predicted_index))
        print(prediction)
        return [{"image": prediction}]
