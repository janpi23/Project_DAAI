import pickle
import os
from pathlib import Path
import sys
from matplotlib import pyplot as plt
import torch
import cv2
from metrics_2D import metrics_2D
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
TAPVID_PATH = PROJECT_ROOT / "data" / "TAPVid" / "tapvid_davis.pkl"
BASELINES_2D_REPO = os.path.join(PROJECT_ROOT, "models", "Baselines_2D")
# Add project root to Python path
sys.path.insert(0, str(PROJECT_ROOT))

with open(TAPVID_PATH, "rb") as f:
    dataset = pickle.load(f)
print(f"Dataset loaded successfully")

# Select the i th video from dataset:
video_name = list(dataset.keys())[7]

# Obtain the data of that video :

video_data = dataset[video_name]
points=video_data["points"] #(25, 99, 2)
occlusion=video_data["occluded"] #(25, 99)
video=video_data["video"] #(99, 480, 854, 3)

print(f"Ground Truth tracks shape: {points.shape}")
print(f"video shape: {video.shape}")
print(f"Occlusion ground truth shape: {occlusion.shape}")

print(f"Min and Max of points: {np.min(points)}, {np.max(points)}")
#Random data for testing metrics :

#occlusion_test = occlusion.copy()
#occlusion_test = np.random.choice([True, False], size=occlusion.shape)
#points_test=np.random.random(points.shape)

height, width = 480, 854

points_pixel = points.copy()

points_pixel[..., 0] *= width
points_pixel[..., 1] *= height


points_gt=points_pixel[18:20,35:38,:]
occlusion_gt=occlusion[18:20,35:38]
print(f"Ground Truth tracks : {points_gt}")
print(f"Occlusion ground truth : {occlusion_gt}")
point_test = np.array([[[566.4422,  155.77777],
  [554.87756, 157.55556],
  [544.6474,  158.44444]],
 [[564.663,   182.66667],
  [553.09845, 178.0],
  [542.8682,  174.88889]]])
occlusion_test = np.array([
    [False, False, False],
   [False, True, True]
])

valid_mask = (occlusion_gt == 0) & (occlusion_test == 0)
distance = np.linalg.norm(points_gt[valid_mask] - point_test[valid_mask], axis=1)
PA_tresh = np.mean(distance < 8)
print(f"Distance between ground truth and test points: {distance}")
print(f"Position Accuracy for threshold 8: {PA_tresh}")

#Computing metrics
metrics = metrics_2D(points_gt, point_test, occlusion_gt, occlusion_test)

print(f"Metrics for video {video_name}:")
print(f"Occlusion Accuracy: {metrics[0]}")
print(f"Position Accuracy: {metrics[1]}")
print(f"Average Jaccard Index: {metrics[2]}")
