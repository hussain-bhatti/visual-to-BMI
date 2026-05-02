""" Train FusionNet (CNN + anthropometric features) for BMI regression & gender classification. """
import argparse, os, random
import pandas as pd
import numpy as np
from PIL import Image
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.preprocessing import StandardScaler
from src.models.fusion_model import FusionNet

class BMIDataset(Dataset):
    def __init__(self, df, images_dir, scaler=None, transform=None):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform
        self.scaler = scaler

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['image_path'].replace('\\', '/').replace('\\', '/')
        # If the path already starts with images_dir, use as-is; else join
        if not os.path.isabs(img_path):
            if img_path.startswith(self.images_dir + '/') or img_path.startswith(self.images_dir + '\\'):
                full_img_path = img_path
            else:
                full_img_path = os.path.join(self.images_dir, img_path)
        else:
            full_img_path = img_path
        img = Image.open(full_img_path).convert('RGB')
        if self.transform: img = self.transform(img)

        anthro = np.array([row['WTR'], row['WHpR'], row['WHdR'], row['HpHdR'], row['Area']], dtype=np.float32)
        if self.scaler: anthro = self.scaler.transform(anthro.reshape(1,-1)).reshape(-1)
        anthro = torch.from_numpy(anthro).float()

        bmi = torch.tensor(row['bmi']).float()
        gender = torch.tensor(1.0 if row['gender_bool'] else 0.0).float()
        return img, anthro, bmi, gender

def train(args):
    df = pd.read_csv(args.features_csv).dropna(subset=['WTR','WHpR','WHdR','HpHdR','Area','bmi'])
    subjects = df['subject_id'].unique()
    np.random.seed(42)
    np.random.shuffle(subjects)
    ntrain = int(len(subjects) * 0.67)
    train_sub = set(subjects[:ntrain])
    train_df = df[df['subject_id'].isin(train_sub)].reset_index(drop=True)
    val_df = df[~df['subject_id'].isin(train_sub)].reset_index(drop=True)

    scaler = StandardScaler().fit(train_df[['WTR','WHpR','WHdR','HpHdR','Area']].values)

    transform = T.Compose([
        T.Resize((224,224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    train_ds = BMIDataset(train_df, args.images_dir, scaler=scaler, transform=transform)
    val_ds = BMIDataset(val_df, args.images_dir, scaler=scaler, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FusionNet(pretrained=True).to(device)
    criterion_reg = nn.L1Loss()
    criterion_cls = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    best_val_mae = 1e9
    for epoch in range(args.epochs):
        model.train()
        running_loss=0.0
        for imgs, anthros, bmis, genders in train_loader:
            imgs, anthros, bmis, genders = imgs.to(device), anthros.to(device), bmis.to(device), genders.to(device)
            optimizer.zero_grad()
            pred_bmi, pred_gender = model(imgs, anthros)
            loss_reg = criterion_reg(pred_bmi, bmis)
            loss_cls = criterion_cls(pred_gender, genders)
            loss = loss_reg + 0.5 * loss_cls
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        train_loss = running_loss / len(train_loader.dataset)

        model.eval()
        total_mae = 0.0; count=0
        with torch.no_grad():
            for imgs, anthros, bmis, genders in val_loader:
                imgs, anthros, bmis = imgs.to(device), anthros.to(device), bmis.to(device)
                pred_bmi, _ = model(imgs, anthros)
                total_mae += torch.sum(torch.abs(pred_bmi - bmis)).item()
                count += imgs.size(0)
        val_mae = total_mae / count
        print(f"Epoch {epoch+1}/{args.epochs}, train_loss={train_loss:.4f}, val_MAE={val_mae:.4f}")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
            torch.save({
                'model_state': model.state_dict(),
                'scaler_mean':scaler.mean_.tolist(),
                'scaler_scale':scaler.scale_.tolist()
            }, args.out_model)
            print("Saved best model to", args.out_model)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--features_csv', required=True)
    parser.add_argument('--images_dir', required=True)
    parser.add_argument('--out_model', default='models/fusion_best.pth')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    train(args)
