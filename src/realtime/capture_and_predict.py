"""
Auto-capture when pose is valid, then predict BMI + Gender.
"""

import cv2
import mediapipe as mp
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import os
import time

from src.models.fusion_model import FusionNet
from src.preprocess.compute_features import process_image


# -------------------------------
# Load trained model + scaler
# -------------------------------
def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    model = FusionNet(pretrained=False)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device).eval()
    scaler_mean = np.array(checkpoint['scaler_mean'])
    scaler_scale = np.array(checkpoint['scaler_scale'])
    return model, scaler_mean, scaler_scale


# -------------------------------
# Predict BMI + Gender
# -------------------------------
def predict(img_path, model, scaler_mean, scaler_scale, device):
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std=[0.229,0.224,0.225])
    ])

    # CNN input
    img = Image.open(img_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    # Anthropometric features
    mp_pose = mp.solutions.pose.Pose(static_image_mode=True,
                                     model_complexity=1,
                                     enable_segmentation=False,
                                     min_detection_confidence=0.5)
    mp_seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)

    feats, note = process_image(img_path, mp_pose, mp_seg)
    if feats is None:
        return None, None, f"Pose not valid: {note}"

    anthro = np.array([
        feats['WTR'],
        feats['WHpR'],
        feats['WHdR'],
        feats['HpHdR'],
        feats['Area']
    ], dtype=np.float32)
    anthro = (anthro - scaler_mean) / scaler_scale
    anthro_tensor = torch.from_numpy(anthro).float().unsqueeze(0).to(device)

    with torch.no_grad():
        pred_bmi, pred_gender = model(img_tensor, anthro_tensor)
        bmi = float(pred_bmi.item())
        gender_prob = torch.sigmoid(pred_gender).item()
        gender = "Female" if gender_prob > 0.5 else "Male"

    return bmi, f"{gender} ({gender_prob:.2f})", None


# -------------------------------
# Live Auto-Capture Interface
# -------------------------------
def run_auto_capture(model_path="models/fusion_best.pth", save_path="captured.jpg"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, scaler_mean, scaler_scale = load_model(model_path, device)

    mp_pose = mp.solutions.pose.Pose(min_detection_confidence=0.5)
    cap = cv2.VideoCapture("http://10.120.137.206:8080/video")

    valid_frames = 0
    REQUIRED_FRAMES = 15  # must hold valid pose for ~0.5s

    print("Stand straight in frame. Auto-capturing when pose is stable...")
    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_pose.process(rgb)

        pose_ok = results.pose_landmarks is not None

        # Draw pose landmarks if detected
        if pose_ok:
            mp.solutions.drawing_utils.draw_landmarks(
                frame, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS
            )
            valid_frames += 1
        else:
            valid_frames = 0

        # Display status
        if pose_ok:
            status = f"Pose OK ({valid_frames}/{REQUIRED_FRAMES})"
            color = (0, 255, 0)
        else:
            status = "Align full body..."
            color = (0, 0, 255)

        cv2.putText(frame, status, (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

        cv2.imshow("BMI Auto-Capture", frame)

        # Auto-capture when stable pose
        if valid_frames >= REQUIRED_FRAMES:
            cv2.imwrite(save_path, frame)
            print(f"Auto-captured image saved to {save_path}")

            bmi, gender, error = predict(save_path, model, scaler_mean, scaler_scale, device)
            if error:
                print("Error:", error)
            else:
                print(f"Predicted BMI: {bmi:.2f}")
                print(f"Predicted Gender: {gender}")

            time.sleep(2)  # small pause
            valid_frames = 0  # reset for next capture

        # Quit key
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_auto_capture()
