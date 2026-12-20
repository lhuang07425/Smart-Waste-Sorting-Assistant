"""ResNet-18 waste classifier fine-tuned on TrashNet and TACO."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from torchvision import models, transforms

from .disposal import CATEGORY_MAP, FALLBACK_CATEGORY

MODELS_DIR = Path(__file__).resolve().parents[1] / "model"
WEIGHTS_FILE = MODELS_DIR / "resnet18_best.pth"


@dataclass
class Prediction:
    label: str
    probability: float


class WasteClassifier:
    """Load the comparison notebook's ResNet-18 and map predictions to disposal categories."""

    def __init__(self, device: str | None = None) -> None:
        if not WEIGHTS_FILE.is_file():
            raise FileNotFoundError(
                f"Missing {WEIGHTS_FILE}. Run Data and ResNet-18 in model_comparison.ipynb."
            )

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(WEIGHTS_FILE, map_location="cpu", weights_only=True)
        self.class_names: List[str] = checkpoint["classes"]
        self.model = self._load_model(checkpoint["model_state_dict"]).to(self.device).eval()
        self.preprocess = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _load_model(self, state_dict: dict[str, torch.Tensor]) -> torch.nn.Module:
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = torch.nn.Sequential(
            torch.nn.Dropout(p=0.4),
            torch.nn.Linear(in_features, len(self.class_names)),
        )
        model.load_state_dict(state_dict)
        return model

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Tuple[str, str, float, List[Prediction]]:
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probabilities = torch.nn.functional.softmax(logits, dim=1)[0]
        prob_values, indices = torch.topk(probabilities, k=min(3, probabilities.size(0)))
        predictions = [
            Prediction(label=self.class_names[idx], probability=float(prob_values[i]))
            for i, idx in enumerate(indices.tolist())
        ]
        category, reason, confidence = self._map_predictions(predictions)
        return category, reason, confidence, predictions

    def _map_predictions(self, preds: List[Prediction]) -> Tuple[str, str, float]:
        best = preds[0]
        label = best.label.lower()
        category = CATEGORY_MAP.get(label, FALLBACK_CATEGORY)
        reason = f"Model predicted '{best.label}'"
        return category, reason, best.probability


__all__ = ["WasteClassifier", "Prediction"]
