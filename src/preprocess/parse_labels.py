import os, argparse
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from src.preprocess.utils import bmi_from_lbs_inches

def parse_filename(fname):
    base = Path(fname).stem
    parts = base.split('_')

    if len(parts) < 5:
        return None

    # subject id = first token
    subject_id = parts[0]

    # find gender token from end
    gender_idx = None
    for i in range(len(parts)-1, -1, -1):
        token = parts[i].lower()
        if token in ('true', 'false', 'female', 'male', 'f', 'm', '0', '1'):
            gender_idx = i
            break
    if gender_idx is None or gender_idx < 2:
        return None

    try:
        height = int(parts[gender_idx - 1])
        weight = int(parts[gender_idx - 2])
    except:
        return None

    gender_token = parts[gender_idx].lower()
    gender_bool = True if gender_token in ('true','1','female','f') else False

    return subject_id, weight, height, gender_bool

def main(dataset_dir, out_csv):
    rows = []
    for root, _, files in os.walk(dataset_dir):
        for f in files:
            if f.lower().endswith(('.jpg','.jpeg','.png')):
                parsed = parse_filename(f)
                if parsed:
                    subject_id, weight, height, gender_bool = parsed
                    bmi = bmi_from_lbs_inches(weight, height)
                    rows.append({
                        'subject_id': subject_id,
                        'image_path': os.path.join(root, f).replace('\\','/'),
                        'filename': f,
                        'weight_lb': weight,
                        'height_in': height,
                        'gender_bool': gender_bool,
                        'bmi': bmi
                    })
                else:
                    print("WARN: cannot parse filename:", f)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print("Saved labels:", out_csv, "rows:", len(df))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', required=True)
    parser.add_argument('--out_csv', required=True)
    args = parser.parse_args()
    main(args.dataset_dir, args.out_csv)
