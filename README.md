# Visual Body to BMI

Real-time gender and BMI prediction from body images using computer vision.

Estimate BMI from full-body images using MediaPipe-based anthropometric features and machine-learning models. The project includes preprocessing utilities, an SVR baseline, a FusionNet model that combines image features with body-ratio features, single-image prediction, evaluation, and realtime capture.

## Repository Contents

```text
assets/                 Static project assets
data/                   Generated CSV files live here locally
dataset/                Local image dataset folder, ignored by git
models/                 Trained model artifacts
src/preprocess/         Filename parsing and MediaPipe feature extraction
src/models/             Training, inference, evaluation, and export scripts
src/realtime/           Webcam/IP-camera auto-capture inference
```

## Setup

Use Python 3.10 or a compatible Python 3 version.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS/Linux, activate with:

```bash
source venv/bin/activate
```

## Data

The image dataset is not included in this repository. It was obtained through a request-based access process, so it should not be redistributed directly from this repo. To request dataset access, contact:

```text
minjiang.aca@gmail.com
```

Put your images under `dataset/`. Image filenames should include at least:

```text
<subjectID>_<imageCode>_<weight_lb>_<height_in>_<gender>.jpg
```

Examples of supported gender tokens are `true`, `false`, `female`, `male`, `f`, `m`, `1`, and `0`.

The `dataset/` folder is ignored because image datasets are usually large, request-controlled, and may contain private personal data. Generated CSV files in `data/` are also ignored and can be rebuilt after dataset access is granted.

## Preprocessing

Parse labels from image filenames:

```powershell
python -m src.preprocess.parse_labels --dataset_dir dataset --out_csv data/labels.csv
```

Extract anthropometric features:

```powershell
python -m src.preprocess.compute_features --labels_csv data/labels.csv --images_dir dataset --out_csv data/features.csv --visualize data/visuals
```

Feature columns include `WTR`, `WHpR`, `WHdR`, `HpHdR`, and `Area`.

## Train Models

Train the SVR baseline:

```powershell
python -m src.models.svr_train --features_csv data/features.csv --out_prefix models/svr_baseline
```

Train the FusionNet model:

```powershell
python -m src.models.train_cnn --features_csv data/features.csv --images_dir dataset --out_model models/fusion_best.pth --epochs 20 --batch_size 16
```

## Run Prediction

Predict BMI and gender for one image:

```powershell
python -m src.models.test_image --image path\to\image.jpg --model models/fusion_best.pth
```

Run SVR inference from a feature row:

```powershell
python -m src.models.svr_infer --features_csv data/features.csv --model_prefix models/svr_baseline --row_index 0
```

Run realtime auto-capture:

```powershell
python -m src.realtime.capture_and_predict
```

If you use a phone/IP camera, update the `cv2.VideoCapture(...)` URL in `src/realtime/capture_and_predict.py`.

## Evaluate

```powershell
python -m src.models.evaluate_fusion --features_csv data/features.csv --images_dir dataset --model models/fusion_best.pth --split val --out_dir reports
```

This writes confusion matrices and metrics under `reports/`, which is ignored by git.

## Export TorchScript

```powershell
python -m src.models.export_torchscript --model models/fusion_best.pth --out models/fusion_best.pt
```

## GitHub Upload

From this folder:

```powershell
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

Notes:

- Do not commit `venv/`, `dataset/`, `__pycache__/`, generated CSVs, captured images, or reports.
- The included `models/fusion_best.pth` is about 45 MB. GitHub accepts files under 100 MB, but Git LFS or GitHub Releases are better for future larger model weights.
- The dataset is not redistributed in this repo. Request access through `minjiang.aca@gmail.com` and review the dataset source/license and privacy requirements before publishing any images or derived labels.
