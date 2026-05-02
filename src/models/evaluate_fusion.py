"""Evaluate FusionNet for BMI regression and gender classification."""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.models.fusion_model import FusionNet


FEATURE_COLS = ["WTR", "WHpR", "WHdR", "HpHdR", "Area"]
BMI_LABELS = ["Underweight", "Normal", "Overweight", "Obese"]
GENDER_LABELS = ["Male", "Female"]


class EvalBMIDataset(Dataset):
    def __init__(self, df, images_dir, scaler_mean, scaler_scale, transform):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.scaler_mean = scaler_mean
        self.scaler_scale = scaler_scale
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def _image_path(self, image_path):
        image_path = str(image_path).replace("\\", "/")
        if os.path.isabs(image_path):
            return image_path
        if image_path.startswith(self.images_dir + "/") or image_path.startswith(self.images_dir + "\\"):
            return image_path
        return os.path.join(self.images_dir, image_path)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self._image_path(row["image_path"])).convert("RGB")
        img = self.transform(img)

        anthro = row[FEATURE_COLS].values.astype(np.float32)
        anthro = (anthro - self.scaler_mean) / self.scaler_scale

        bmi = np.float32(row["bmi"])
        gender = np.float32(1.0 if bool(row["gender_bool"]) else 0.0)
        return img, torch.from_numpy(anthro).float(), torch.tensor(bmi), torch.tensor(gender)


def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    model = FusionNet(pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    scaler_mean = np.array(checkpoint["scaler_mean"], dtype=np.float32)
    scaler_scale = np.array(checkpoint["scaler_scale"], dtype=np.float32)
    return model, scaler_mean, scaler_scale


def split_dataframe(df, split):
    subjects = df["subject_id"].unique()
    np.random.seed(42)
    np.random.shuffle(subjects)
    ntrain = int(len(subjects) * 0.67)
    train_subjects = set(subjects[:ntrain])

    if split == "train":
        return df[df["subject_id"].isin(train_subjects)].reset_index(drop=True)
    if split == "val":
        return df[~df["subject_id"].isin(train_subjects)].reset_index(drop=True)
    return df.reset_index(drop=True)


def bmi_category(values):
    values = np.asarray(values)
    categories = np.empty(values.shape, dtype=object)
    categories[values < 18.5] = "Underweight"
    categories[(values >= 18.5) & (values < 25.0)] = "Normal"
    categories[(values >= 25.0) & (values < 30.0)] = "Overweight"
    categories[values >= 30.0] = "Obese"
    return categories


def save_matrix(matrix, labels, out_csv, out_png=None, title="Confusion Matrix"):
    pd.DataFrame(matrix, index=[f"true_{x}" for x in labels], columns=[f"pred_{x}" for x in labels]).to_csv(out_csv)

    if out_png is None:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"matplotlib is not installed, skipped image plot: {out_png}")
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, scaler_mean, scaler_scale = load_model(args.model, device)

    df = pd.read_csv(args.features_csv).dropna(subset=FEATURE_COLS + ["bmi", "gender_bool", "image_path"])
    df = split_dataframe(df, args.split)
    if df.empty:
        raise ValueError("No evaluation rows found after filtering/splitting.")

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dataset = EvalBMIDataset(df, args.images_dir, scaler_mean, scaler_scale, transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    true_bmi, pred_bmi, true_gender, pred_gender = [], [], [], []
    with torch.no_grad():
        for imgs, anthros, bmis, genders in loader:
            imgs = imgs.to(device)
            anthros = anthros.to(device)
            bmi_logits, gender_logits = model(imgs, anthros)

            true_bmi.extend(bmis.numpy().tolist())
            pred_bmi.extend(bmi_logits.cpu().numpy().tolist())
            true_gender.extend(genders.numpy().astype(int).tolist())
            pred_gender.extend((torch.sigmoid(gender_logits).cpu().numpy() >= args.gender_threshold).astype(int).tolist())

    true_bmi = np.array(true_bmi)
    pred_bmi = np.array(pred_bmi)
    true_gender = np.array(true_gender)
    pred_gender = np.array(pred_gender)

    gender_cm = confusion_matrix(true_gender, pred_gender, labels=[0, 1])
    gender_acc = accuracy_score(true_gender, pred_gender)

    true_bmi_cat = bmi_category(true_bmi)
    pred_bmi_cat = bmi_category(pred_bmi)
    bmi_cm = confusion_matrix(true_bmi_cat, pred_bmi_cat, labels=BMI_LABELS)
    bmi_cat_acc = accuracy_score(true_bmi_cat, pred_bmi_cat)
    bmi_tolerance_acc = np.mean(np.abs(true_bmi - pred_bmi) <= args.bmi_tolerance)

    mae = mean_absolute_error(true_bmi, pred_bmi)
    rmse = mean_squared_error(true_bmi, pred_bmi, squared=False)
    r2 = r2_score(true_bmi, pred_bmi)

    print(f"Rows evaluated: {len(df)}")
    print(f"Split: {args.split}")
    print("\nGender confusion matrix rows=true, cols=pred [Male, Female]:")
    print(gender_cm)
    print(f"Gender accuracy: {gender_acc:.4f}")
    print(classification_report(true_gender, pred_gender, target_names=GENDER_LABELS, zero_division=0))

    print("BMI regression metrics:")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")
    print(f"BMI tolerance accuracy (+/- {args.bmi_tolerance}): {bmi_tolerance_acc:.4f}")

    print("\nBMI category confusion matrix rows=true, cols=pred [Underweight, Normal, Overweight, Obese]:")
    print(bmi_cm)
    print(f"BMI category accuracy: {bmi_cat_acc:.4f}")

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        save_matrix(
            gender_cm,
            GENDER_LABELS,
            os.path.join(args.out_dir, "gender_confusion_matrix.csv"),
            os.path.join(args.out_dir, "gender_confusion_matrix.png"),
            "Gender Confusion Matrix",
        )
        save_matrix(
            bmi_cm,
            BMI_LABELS,
            os.path.join(args.out_dir, "bmi_category_confusion_matrix.csv"),
            os.path.join(args.out_dir, "bmi_category_confusion_matrix.png"),
            "BMI Category Confusion Matrix",
        )
        print(f"\nSaved confusion matrices to: {args.out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", default="data/features.csv")
    parser.add_argument("--images_dir", default=".")
    parser.add_argument("--model", default="models/fusion_best.pth")
    parser.add_argument("--split", choices=["val", "train", "all"], default="val")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gender_threshold", type=float, default=0.5)
    parser.add_argument("--bmi_tolerance", type=float, default=2.0)
    parser.add_argument("--out_dir", default="reports")
    args = parser.parse_args()
    evaluate(args)
