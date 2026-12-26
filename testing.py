import pickle
import os
from pathlib import Path
import sys
from matplotlib import pyplot as plt
import torch
import cv2
import numpy as np
from PIL import Image
import time


PROJECT_ROOT = Path(__file__).resolve().parent
TAPVID_PATH = PROJECT_ROOT / "data" / "TAPVid" / "tapvid_davis.pkl"
VGGT_REPO = os.path.join(PROJECT_ROOT, "models", "VGGT")


with open(TAPVID_PATH, "rb") as f:
    dataset = pickle.load(f)

print (f"Dataset loaded successfully")

#importing the vggt model :

sys.path.insert(0, VGGT_REPO)
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device utilisé :", device)

# Chargement du modèle pré-entraîné
model = VGGT.from_pretrained("facebook/VGGT-1B")
model.to(device)
model.eval()  # Mettre le modèle en mode évaluation

print('Model loaded successfully')


# Select the i th video from dataset:
video_name = list(dataset.keys())[7]

# Obtain the data of that video :

video_data = dataset[video_name]
points=video_data["points"]
occlusion=video_data["occluded"]
video=video_data["video"]


# Configuration

vid_index = 4


# Récupération des données

sequence = list(dataset.values())[vid_index]

video = np.asarray(sequence["video"])
points = np.asarray(sequence["points"])
occluded = np.asarray(sequence["occluded"])

T, H, W, C = video.shape

# Sélection des points visibles à t=0

valid_ids = np.where(~occluded[:, 0])[0]
points_gt = points[valid_ids]

# Dimensions de prétraitement VGGT

NEW_W = 518
NEW_H = round((H * NEW_W / W) / 14) * 14

scale_x = NEW_W / W
scale_y = NEW_H / H

# Prétraitement des images
frames = []

for frame in video[:]:

    img = Image.fromarray(frame)
    img = img.resize(
        (NEW_W, NEW_H),
        Image.Resampling.BICUBIC
    )

    img = np.asarray(img).astype(np.float32) / 255.0

    frames.append(
        torch.from_numpy(img).permute(2, 0, 1)
    )

images = torch.stack(frames).to(device)

# Coordonnées des points de requête


query_xy = points_gt[:, 0, :].copy()

query_xy[:, 0] *= (W - 1) * scale_x
query_xy[:, 1] *= (H - 1) * scale_y

query_points = torch.from_numpy(
    query_xy.astype(np.float32)
).to(device)

print("Images :", images.shape)
print("Query points :", query_points.shape)
print("Résolution VGGT :", NEW_W, "x", NEW_H)
print("Nombre de points :", len(valid_ids))

# Inférence
model.eval()

with torch.no_grad():

    # Ajouter la dimension batch
    images_batch = images.unsqueeze(0)
    queries_batch = query_points.unsqueeze(0)

    # Extraction des features
    aggregated_tokens_list, patch_start_idx = model.aggregator(
        images_batch
    )

    # Prédiction des trajectoires
    track_list, vis_scores, conf_scores = model.track_head(
        aggregated_tokens_list,
        images=images_batch,
        patch_start_idx=patch_start_idx,
        query_points=queries_batch
    )

# Récupérer la dernière itération
pred_tracks = track_list[-1][0].cpu().numpy()
pred_visibility = vis_scores[0].cpu().numpy()
pred_confidence = conf_scores[0].cpu().numpy()

print("Inférence VGGT terminée.")
print("Tracks :", pred_tracks.shape)
print("Visibility :", pred_visibility.shape)
print("Confidence :", pred_confidence.shape)

# Conversion des prédictions vers la résolution originale

pred_tracks_original = pred_tracks.copy()
pred_tracks_original[:, :, 0] /= scale_x
pred_tracks_original[:, :, 1] /= scale_y

# Coordonnées Ground Truth en pixels

gt_tracks = points_gt[:, :, :].copy()
gt_tracks[:, :, 0] *= (W - 1)
gt_tracks[:, :, 1] *= (H - 1)



# Affichage de la frame séléctionnée :

frame_idx = 35
print(T)
plt.figure(figsize=(12, 7))
plt.imshow(video[frame_idx])

plt.scatter(
    gt_tracks[:, frame_idx, 0],
    gt_tracks[:, frame_idx, 1],
    c="lime",
    marker="o",
    s=80,
    label="Ground Truth"
)

plt.scatter(
    pred_tracks_original[frame_idx, :, 0],
    pred_tracks_original[frame_idx, :, 1],
    c="red",
    marker="x",
    s=80,
    label="VGGT"
)

plt.title(f"VGGT TrackHead - {video_name}, frame {frame_idx}")
plt.legend()
plt.axis("off")
plt.show()