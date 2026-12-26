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
from torch import device

PROJECT_ROOT = Path(__file__).resolve().parent
TAPVID_PATH = PROJECT_ROOT / "data" / "TAPVid" / "tapvid_davis.pkl"
VGGT_REPO = PROJECT_ROOT / "models" / "VGGT"
VGGT_CHECKPOINT = VGGT_REPO / "checkpoints" / "model.pt"

with open(TAPVID_PATH, "rb") as f:
    dataset = pickle.load(f)

print (f"Dataset loaded successfully")


#importing the vggt model :

sys.path.insert(0, str(VGGT_REPO))
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

# Initialize model architecture
model = VGGT()

# Load pretrained weights from local checkpoint
checkpoint = torch.load(
    VGGT_CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint)

# Move model to selected device
model.to(device)
model.eval()

print("Model loaded successfully")