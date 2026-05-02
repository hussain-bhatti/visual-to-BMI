
try:
    import argparse, os, math
    from pathlib import Path
    import pandas as pd
    import numpy as np
    import cv2
    from tqdm import tqdm
    import mediapipe as mp
    from src.preprocess.utils import euclidean, ensure_dir
    print(f"[DEBUG] Imported necessary libraries.")
except Exception as e:
    print(f"[IMPORT ERROR] {e}")
    import sys
    sys.exit(1)

mp_pose = mp.solutions.pose
mp_selfie = mp.solutions.selfie_segmentation

# Map MediaPipe PoseLandmark indices to friendly names we need
LANDMARKS = mp_pose.PoseLandmark

def landmark_to_pixel(landmark, width, height):
    # landmark.x, landmark.y are normalized
    return int(landmark.x * width), int(landmark.y * height)

def get_required_landmarks(pose_landmarks, image_w, image_h):
    # returns dict of needed pixel coords (x,y) or None if not available
    L = {}
    def grab(name, idx):
        try:
            lm = pose_landmarks.landmark[idx]
            if lm.visibility < 0.1 and lm.presence < 0.1:
                return None
            return landmark_to_pixel(lm, image_w, image_h)
        except Exception:
            return None
    # required ones per paper: nose, left ear, right ear, center shoulder, left hip, right hip, left knee, right knee, left shoulder, right shoulder
    left_sh = grab('left_shoulder', LANDMARKS.LEFT_SHOULDER)
    right_sh = grab('right_shoulder', LANDMARKS.RIGHT_SHOULDER)
    left_hip = grab('left_hip', LANDMARKS.LEFT_HIP)
    right_hip = grab('right_hip', LANDMARKS.RIGHT_HIP)
    left_knee = grab('left_knee', LANDMARKS.LEFT_KNEE)
    right_knee = grab('right_knee', LANDMARKS.RIGHT_KNEE)
    nose = grab('nose', LANDMARKS.NOSE)
    left_ear = grab('left_ear', LANDMARKS.LEFT_EAR)
    right_ear = grab('right_ear', LANDMARKS.RIGHT_EAR)
    left_eye = grab('left_eye', LANDMARKS.LEFT_EYE)
    right_eye = grab('right_eye', LANDMARKS.RIGHT_EYE)

    # center shoulder coordinate = average of left_sh and right_sh if both exist
    if left_sh and right_sh:
        cs = ((left_sh[0] + right_sh[0]) / 2.0, (left_sh[1] + right_sh[1]) / 2.0)
    else:
        cs = None

    return {
        'nose': nose,
        'left_ear': left_ear,
        'right_ear': right_ear,
        'left_eye': left_eye,
        'right_eye': right_eye,
        'center_shoulder': cs,
        'left_hip': left_hip,
        'right_hip': right_hip,
        'left_knee': left_knee,
        'right_knee': right_knee,
        'left_shoulder': left_sh,
        'right_shoulder': right_sh
    }

def compute_anthro_features(mask, landmarks, img_w, img_h):
    """
    mask: binary mask (0 background, 1 body) as numpy array HxW
    landmarks: dict with pixel coords for required joints (or None)
    returns: dict with WTR, WHpR, WHdR, HpHdR, Area (or None for invalid)
    Implemented per the paper Eqns (1)-(8). See paper for reference. :contentReference[oaicite:4]{index=4}
    """
    # Basic checks
    needed = ['left_hip','right_hip','left_knee','right_knee','center_shoulder','nose']
    for n in needed:
        if landmarks.get(n) is None:
            return None, "missing_landmark_"+n

    # Convert coords to floats
    xlh, ylh = landmarks['left_hip']; xrh, yrh = landmarks['right_hip']
    yk = (landmarks['left_knee'][1] + landmarks['right_knee'][1]) / 2.0
    yh = (ylh + yrh) / 2.0
    yn = landmarks['nose'][1]
    cs = landmarks['center_shoulder']
    if cs is None:
        return None, "missing_center_shoulder"
    ycs = cs[1]
    xcs = cs[0]

    # vertical locations
    yw = (2.0/3.0) * yh + (1.0/6.0) * (yn + ycs)   # waist vertical
    yt = 0.5 * (yk + yh)  # thigh vertical

    # helper to find left/right background pixel along a row y
    H, W = mask.shape
    def find_left_boundary(yrow, center_x):
        x = int(round(center_x))
        x = max(0, min(W-1, x))
        # move left until mask[yrow,x] == 0 (background)
        for xi in range(x, -1, -1):
            if mask[int(round(yrow)), xi] == 0:
                return xi+1
        return 0

    def find_right_boundary(yrow, center_x):
        x = int(round(center_x))
        x = max(0, min(W-1, x))
        for xi in range(x, W):
            if mask[int(round(yrow)), xi] == 0:
                return xi-1
        return W-1

    # waist boundaries (plwb, prwb) using Eqns (1)-(2) with center_x ~ xcs
    c_x = xcs
    ylwb_x = find_left_boundary(yw, c_x)
    yrwb_x = find_right_boundary(yw, c_x)
    plwb = (ylwb_x, int(round(yw)))
    prwb = (yrwb_x, int(round(yw)))

    # thigh boundaries at yt
    xltb = find_left_boundary(yt, c_x)
    xrtb = find_right_boundary(yt, c_x)
    pltb = (xltb, int(round(yt)))
    prtb = (xrtb, int(round(yt)))

    # hip boundaries at yh (use hip center x ~ xcs as approximation or average hip x)
    # Use direct hip joints x as center for hip boundary search
    x_hip_center = (xlh + xrh) / 2.0
    xlhb = find_left_boundary(yh, x_hip_center)
    xrhb = find_right_boundary(yh, x_hip_center)
    plhb = (xlhb, int(round(yh)))
    prhb = (xrhb, int(round(yh)))

    # head width: prefer ears, fall back to eyes
    if landmarks.get('left_ear') is not None and landmarks.get('right_ear') is not None:
        ple = landmarks['left_ear']; pre = landmarks['right_ear']
    elif landmarks.get('left_eye') is not None and landmarks.get('right_eye') is not None:
        ple = landmarks['left_eye']; pre = landmarks['right_eye']
    else:
        return None, "missing_head_landmarks"

    # now distances
    waist_w = euclidean(plwb, prwb)
    thigh_w = 0.5 * euclidean(pltb, prtb)  # per paper thigh width is half of distance between left+right thigh boundary
    hip_w = euclidean(plhb, prhb)
    head_w = euclidean(ple, pre)

    # avoid zero divisors
    if thigh_w == 0 or hip_w == 0 or head_w == 0:
        return None, "zero_width"

    WTR = waist_w / thigh_w
    WHpR = waist_w / hip_w
    WHdR = waist_w / head_w
    HpHdR = hip_w / head_w

    # Area: number of pixels between yw and yh that are labeled body (mask==1)
    y_min = int(max(0, min(round(yw), round(yh))))
    y_max = int(min(H-1, max(round(yw), round(yh))))
    if y_max <= y_min:
        return None, "invalid_vertical_range"

    pixels_between = int(np.sum(mask[y_min:y_max+1, :]))
    denom = (abs(yh - yw) * 0.5 * (waist_w + hip_w))
    if denom == 0:
        return None, "area_div_zero"
    Area = float(pixels_between) / denom

    feats = {
        'WTR': float(WTR),
        'WHpR': float(WHpR),
        'WHdR': float(WHdR),
        'HpHdR': float(HpHdR),
        'Area': float(Area)
    }
    return feats, None

def process_image(img_path, pose, seg, visualize_dir=None):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None, "read_error"
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    # MediaPipe expects uint8 images
    results_pose = pose.process(img_rgb)
    results_seg = seg.process(img_rgb)
    if not results_pose.pose_landmarks:
        return None, "no_pose"
    # build mask (threshold segmentation)
    if results_seg.segmentation_mask is None:
        return None, "no_seg"
    mask = (results_seg.segmentation_mask > 0.5).astype('uint8')
    # resize mask to image size (already same shape)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) if results_seg.segmentation_mask.shape[:2] != (h,w) else mask
    # landmarks to pixel
    landmarks = get_required_landmarks(results_pose.pose_landmarks, w, h)
    feats, note = compute_anthro_features(mask, landmarks, w, h)
    if visualize_dir and feats is not None:
        import os
        os.makedirs(visualize_dir, exist_ok=True)
        vis = img_bgr.copy()
        # overlay mask
        alpha = 0.6
        mask3 = np.stack([mask*255]*3, axis=-1).astype('uint8')
        vis = cv2.addWeighted(vis, 1.0, mask3, alpha, 0)
        # draw landmarks used:
        for k,v in landmarks.items():
            if v is None: continue
            cv2.circle(vis, (int(round(v[0])), int(round(v[1]))), 3, (0,255,0), -1)
        base = os.path.basename(img_path)
        cv2.imwrite(os.path.join(visualize_dir, base), vis)

    return feats if feats is not None else None, note

def main(labels_csv, images_dir, out_csv, visualize_dir=None):
    print(f"[DEBUG] Reading labels CSV: {labels_csv}")
    df = pd.read_csv(labels_csv)
    print(f"[DEBUG] Loaded {len(df)} rows from labels CSV.")
    mp_pose_module = mp_pose.Pose(static_image_mode=True, model_complexity=1, enable_segmentation=False, min_detection_confidence=0.5)
    mp_seg = mp_selfie.SelfieSegmentation(model_selection=1)
    results = []
    ensure_dir(os.path.dirname(out_csv))
    if visualize_dir:
        ensure_dir(visualize_dir)
    print(f"[DEBUG] Starting image processing loop...")
    print(f"[DEBUG] First 5 image paths from labels CSV:")
    for i in range(min(5, len(df))):
        print(f"  Row {i}: image_path={df.iloc[i]['image_path']}")
    print("[DEBUG] About to start image processing for-loop...")
    for idx, (index, row) in enumerate(df.iterrows()):
        print(f"[DEBUG] For-loop entered for row {idx}")
        try:
            print(f"[DEBUG] Entered try block for row {idx}")
            print(f"[DEBUG] Entering image processing for row {idx}")
            print(f"[DEBUG] Processing row {idx}: {row}")
            img_path = row['image_path']
            print(f"[DEBUG] Raw image path from CSV: {img_path}")
            # Use the CSV path directly if relative, else use as absolute
            if not os.path.isabs(img_path):
                img_full = os.path.normpath(img_path)
            else:
                img_full = img_path
            print(f"[DEBUG] Resolved full image path: {img_full}")
            if not os.path.exists(img_full):
                print(f"[WARN] File not found: {img_full}")
                continue
            feats, note = process_image(img_full, mp_pose_module, mp_seg, visualize_dir)
            print(f"[DEBUG] Features: {feats}, Note: {note}")
            rec = {
                'image_path': img_full,
                'subject_id': row['subject_id'],
                'weight_lb': row['weight_lb'],
                'height_in': row['height_in'],
                'gender_bool': row['gender_bool'],
                'bmi': row['bmi'],
                'WTR': None,
                'WHpR': None,
                'WHdR': None,
                'HpHdR': None,
                'Area': None,
                'note': note
            }
            if feats:
                rec.update({
                    'WTR': feats['WTR'],
                    'WHpR': feats['WHpR'],
                    'WHdR': feats['WHdR'],
                    'HpHdR': feats['HpHdR'],
                    'Area': feats['Area'],
                    'note': None
                })
            results.append(rec)
        except Exception as e:
            print(f"[ERROR] Exception processing row {idx}: {e}")
    print(f"[DEBUG] Finished processing all images. Writing output CSV: {out_csv}")
    out_df = pd.DataFrame(results)
    out_df.to_csv(out_csv, index=False)
    print("Wrote features to", out_csv)

if __name__ == '__main__':
    print("[DEBUG] Starting compute_features.py main entry point.")
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels_csv', required=True)
    parser.add_argument('--images_dir', required=True)
    parser.add_argument('--out_csv', required=True)
    parser.add_argument('--visualize', default=None, help="optional output dir for overlay visualizations")
    args = parser.parse_args()
    print(f"[DEBUG] Args: {args}")
    main(args.labels_csv, args.images_dir, args.out_csv, args.visualize)
