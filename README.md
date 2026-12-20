# Smart Waste Sorting API

The Smart Waste Sorting Assistant uses a FastAPI service and a ResNet-18 classifier to identify waste in photos and suggest a disposal category.

## Model comparison

The [comparison notebook](model_comparison.ipynb) evaluates six classifiers on the same 1,251 held-out examples from TrashNet and TACO.

| Model | How it classifies waste | Test accuracy | Median latency |
|---|---|---:|---:|
| ResNet-18 | The notebook fine-tunes the last stage of this pretrained convolutional network and trains a new six-class classifier. | 84.65% | **5.87 ms** |
| Vision GNN (ViG-Tiny) | ViG-Tiny connects similar image patches in a graph and learns from their relationships. | 82.81% | 32.68 ms |
| DINOv3 + kNN | The five most similar training images vote on the label, with closer matches receiving more weight. | **85.69%** | 18.28 ms |
| DINOv3 + Prototype | The classifier averages the projected DINOv3 embeddings of all training examples in each class and assigns each image to the closest average by cosine similarity. | 82.73% | 17.79 ms |
| DINOv3 + Random Forest | A forest of 300 decision trees predicts the class from frozen DINOv3 features. | 75.22% | 35.72 ms |
| CLIP ViT-B/32 | CLIP matches each image to text descriptions of the six classes without training on waste examples. | 62.67% | 13.03 ms |

**We chose ResNet-18 for the API** because it was fastest (5.87 ms median, 9.27 ms at the 95th percentile) and had the lowest error on object crops from TACO's real-world photos (16.44% versus 19.65% for DINOv3 + kNN). DINOv3 + kNN led overall by 1.04 percentage points thanks to TrashNet's studio photos, where its error rate was 6.36% versus 13.72% for ResNet-18. It classified 37 more TrashNet photos correctly but missed 24 more TACO crops.

The [benchmark](results/test_results.csv) measured single-image latency on a system with an NVIDIA GeForce RTX 2080 SUPER. Timing starts after loading, decoding and cropping the image and covers preprocessing through the final prediction.

## Setup

Run these commands from the project root to install the API and notebook dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Prepare the datasets

1. **[TrashNet](https://github.com/garythung/trashnet)** — Place the six class folders directly under `dataset/trashnet/` for both the API trainer and the notebook.
2. **[TACO](https://github.com/pedropro/TACO)** — Place `annotations.json` and the `batch_*` image folders under `dataset/taco/`. The notebook crops labeled objects from these photos.

### Run the comparison

Open [model_comparison.ipynb](model_comparison.ipynb) from the project root and select `.venv` as the kernel. Run **Data** once per session, then run any model section. The DINOv3, CLIP and testing sections require a CUDA-enabled PyTorch installation.

For Vision GNN and testing, place `vig.py` and `gcn_lib/` from [Huawei's ViG implementation](https://github.com/huawei-noah/Efficient-AI-Backbones/tree/master/vig_pytorch) in `../Efficient-AI-Backbones/vig_pytorch/`. Once all six models are saved in `model/`, run **Testing** to write predictions, timings and summary metrics to `results/`.

### API model

The API loads the weights and class order from `model/resnet18_best.pth`, trained on TrashNet photos and TACO crops. [Disposal rules](backend/disposal.py) map the predicted class to a bin. With this checkpoint in place, you can start the API without downloading datasets or retraining.

To recreate the checkpoint, run **Data** and **ResNet-18** in the notebook, then restart the API. The standalone `backend/train.py` script trains a separate TrashNet-only baseline.

### Run the API

```powershell
uvicorn backend.app:app --reload
```

CORS is enabled for local development so the static frontend can call the API from `http://localhost` or when opened directly via `file://`.

## Request format

Send a `multipart/form-data` POST to `/classify` with the image in the `file` field.

```powershell
curl.exe -F "file=@dataset/trashnet/plastic/plastic81.jpg" http://localhost:8000/classify
```

The API returns the disposal category and the three most likely classes. Probabilities below are rounded.

```json
{
  "category": "recycle",
  "emoji": "♻️",
  "color": "#0ea5e9",
  "confidence": 0.9822,
  "reason": "Model predicted 'plastic'",
  "predictions": [
    {"label": "plastic", "probability": 0.9822},
    {"label": "glass", "probability": 0.0150},
    {"label": "trash", "probability": 0.0020}
  ]
}
```

The frontend consumes `category`, `emoji`, `color`, `confidence`, and `reason` to render the results UI.
