# Smart Waste Sorting API

The Smart Waste Sorting Assistant uses a FastAPI service and a ResNet-18 classifier to identify waste in photos and suggest a disposal category.

## Model comparison

The [comparison notebook](model_comparison.ipynb) evaluates six classifiers on the same 1,251 held-out TrashNet photos and TACO object crops. DINOv3 + kNN achieved the highest accuracy, while ResNet-18 was fastest and finished just 1.04 percentage points behind.

| Model | How it classifies waste | Test accuracy | Median latency |
|---|---|---:|---:|
| ResNet-18 | The notebook fine-tunes the last stage of this pretrained convolutional network and trains a new six-class classifier. | 84.65% | **5.87 ms** |
| Vision GNN (ViG-Tiny) | ViG-Tiny connects similar image patches in a graph and learns from their relationships. | 82.81% | 32.68 ms |
| DINOv3 + kNN | The five most similar training images vote on the label, with closer matches receiving more weight. | **85.69%** | 18.28 ms |
| DINOv3 + Prototype | The model learns from small sets of labeled examples and predicts the class with the nearest average embedding. | 82.73% | 17.79 ms |
| DINOv3 + Random Forest | A forest of 300 decision trees predicts the class from frozen DINOv3 features. | 75.22% | 35.72 ms |
| CLIP ViT-B/32 | CLIP matches each image to text descriptions of the six classes without training on waste examples. | 62.67% | 13.03 ms |

The benchmark measured single-image latency on a system with an NVIDIA GeForce RTX 2080 SUPER. Timing starts after loading, decoding and cropping the image and covers preprocessing through the final prediction.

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

### Train the API model

The API trainer uses the TrashNet class folders.

```powershell
python backend/train.py --data-dir dataset/trashnet --epochs 4 --batch-size 32
```

The trainer saves the API's model files in `model/` by default.

- `trashnet_resnet18.pth` contains the ResNet-18 weights used by the API.
- `trashnet_meta.json` supplies the class names and disposal categories.

The comparison notebook's `resnet18_best.pth` and `vig_tiny_best.pth` checkpoints include training metadata. Load their weights from the `model_state_dict` key.

### Run the API

```powershell
uvicorn backend.app:app --reload
```

CORS is enabled for local development so the static frontend can call the API from `http://localhost` or when opened directly via `file://`.

## Request format

Send a `multipart/form-data` POST to `/classify` with the file field named `file`:

```powershell
curl.exe -F "file=@dataset/trashnet/plastic/plastic1.jpg" http://localhost:8000/classify
```

Example response:

```json
{
  "category": "recycle",
  "emoji": "recycle",
  "color": "#0ea5e9",
  "confidence": 0.78,
  "reason": "Model predicted 'glass', routing to recycle",
  "predictions": [
    {"label": "glass", "probability": 0.78},
    {"label": "plastic", "probability": 0.18},
    {"label": "metal", "probability": 0.02}
  ]
}
```

The frontend consumes `category`, `emoji`, `color`, `confidence`, and `reason` to render the results UI.
