import argparse
import pandas as pd
import joblib
import os

def main(features_csv, model_prefix, image_path=None, row_index=0):
    # Load features
    df = pd.read_csv(features_csv)

    # Load model and scaler
    scaler = joblib.load(f"{model_prefix}_scaler.joblib")

    # Try two possible naming conventions
    model_file = f"{model_prefix}_model.joblib"
    if not os.path.exists(model_file):
        model_file = f"{model_prefix}.joblib"

    model = joblib.load(model_file)


    # Select row
    if image_path:
        row = df[df["image_path"] == image_path]
        if row.empty:
            raise ValueError(f"Image {image_path} not found in {features_csv}")
        row = row.iloc[0]
    else:
        row = df.iloc[row_index]

    # Prepare features
    X = row[["WTR", "WHpR", "WHdR", "HpHdR", "Area"]].values.reshape(1, -1)
    X = scaler.transform(X)

    # Predict
    y_pred = model.predict(X)

    print("--------------------------------------------------")
    print(f"Image: {row['image_path']}")
    print(f"Ground Truth BMI: {row['bmi']}")
    print(f"Predicted BMI:   {y_pred[0]}")
    print("--------------------------------------------------")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_csv", default="data/features.csv")
    parser.add_argument("--model_prefix", default="models/svr_baseline")
    parser.add_argument("--image_path", help="Path of image from features.csv")
    parser.add_argument("--row_index", type=int, default=0, help="Row index if image_path not given")
    args = parser.parse_args()

    main(args.features_csv, args.model_prefix, args.image_path, args.row_index)
