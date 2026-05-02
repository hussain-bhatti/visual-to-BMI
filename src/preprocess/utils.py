import os
import math

def euclidean(p1, p2):
    """Compute Euclidean distance between two 2D points (x1,y1), (x2,y2)."""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def ensure_dir(path):
    """Ensure a directory exists (create if not)."""
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def bmi_from_lbs_inches(weight_lb, height_in):
    """Compute BMI from weight in pounds and height in inches."""
    return 703.0 * float(weight_lb) / (float(height_in) ** 2)
