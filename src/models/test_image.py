"""
Test FusionNet on a single new image with anthropometric feature extraction.
"""

import argparse, os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import cv2
import mediapipe as mp

from src.models.fusion_model import FusionNet
from src.preprocess.compute_features import process_image


def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    model = FusionNet(pretrained=False)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device).eval()

    scaler_mean = np.array(checkpoint['scaler_mean'])
    scaler_scale = np.array(checkpoint['scaler_scale'])
    return model, scaler_mean, scaler_scale


def extract_features(img_path):
    """Extract anthropometric features (WTR, WHpR, WHdR, HpHdR, Area)."""
    mp_pose = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5
    )
    mp_seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)

    feats, note = process_image(img_path, mp_pose, mp_seg, visualize_dir=None)
    if feats is None:
        raise RuntimeError(f"Could not extract features from {img_path}: {note}")

    return np.array([
        feats['WTR'],
        feats['WHpR'],
        feats['WHdR'],
        feats['HpHdR'],
        feats['Area']
    ], dtype=np.float32)


def classify_bmi_level(bmi: float) -> str:
    """
    Classify BMI into Underweight, Normal, Overweight, Obese.
    Adds tolerance of ±1.0 around boundaries to handle model MAE.
    """
    tol = 1.0  # tolerance in BMI points
    if bmi <= 18.49 + tol:
        return "Underweight"
    elif 18.51 - tol <= bmi <= 24.89 + tol:
        return "Normal"
    elif 24.91 - tol <= bmi <= 29.90 + tol:
        return "Overweight"
    elif bmi >= 29.91 - tol:
        return "Obese"
    else:
        return "Uncertain"


def predict_single(img_path, model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, scaler_mean, scaler_scale = load_model(model_path, device)

    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std=[0.229,0.224,0.225])
    ])

    # Load image (for CNN branch)
    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)

    # Extract anthropometric features
    anthro = extract_features(img_path)
    anthro_scaled = (anthro - scaler_mean) / scaler_scale
    anthro_tensor = torch.from_numpy(anthro_scaled).float().unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        pred_bmi, pred_gender = model(img_tensor, anthro_tensor)
        bmi = float(pred_bmi.item())
        gender_prob = torch.sigmoid(pred_gender).item()
        gender = "Female" if gender_prob > 0.5 else "Male"

    # Classify into level
    level = classify_bmi_level(bmi)

    return bmi, gender, gender_prob, level


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to test image")
    parser.add_argument("--model", default="models/fusion_best.pth", help="Path to trained model")
    args = parser.parse_args()

    try:
        bmi, gender, prob, level = predict_single(args.image, args.model)
        print(f"Predicted BMI: {bmi:.2f}")
        print(f"Predicted Gender: {gender} (prob={prob:.3f})")
        print(f"BMI Category (Level): {level}")
    except Exception as e:
        print(f"Error: {e}")
