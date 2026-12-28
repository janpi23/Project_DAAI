
import torch
import numpy as np
from PIL import Image
from torchvision import transforms


def extract_dinov3_features(
    video,
    model,
    device,
    image_size=(480, 848),
    batch_size=4
):
    """
    Extract DINOv3 patch features from a TAP-Vid video.

    Parameters
    ----------
    video : np.ndarray
        Video with shape (T, H, W, 3), RGB, uint8.

    model : torch.nn.Module
        DINOv3 model (e.g. ViT-S/16).

    device : torch.device
        Device used for inference.

    image_size : tuple
        Resized image dimensions (H, W).
        Both dimensions must be multiples of 16.

    batch_size : int
        Number of frames processed simultaneously.

    Returns
    -------
    features_video : torch.Tensor
        Shape: (T, H_patch, W_patch, D).
        D = 384 for ViT-S.
    """

    model.eval()
    model.to(device)

    T, H, W, C = video.shape

    assert C == 3, "Video must have 3 RGB channels."

    # Image preprocessing
    preprocess = transforms.Compose([
        transforms.Resize(
            image_size,
            interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        )
    ])

    # Convert frames to tensors
    frames = []

    for frame in video:
        frame = Image.fromarray(frame.astype(np.uint8))
        frames.append(preprocess(frame))

    frames = torch.stack(frames)

    # Extract features by batches
    features_list = []

    with torch.inference_mode():

        for start in range(0, T, batch_size):

            batch = frames[start:start + batch_size].to(device)

            output = model.forward_features(batch)

            # Extract normalized patch tokens
            patch_features = output["x_norm_patchtokens"]

            features_list.append(patch_features.cpu())

    # Concatenate all batches
    features_video = torch.cat(features_list, dim=0)

    # Reshape flattened patch grid into 2D grid
    H_patch = image_size[0] // 16
    W_patch = image_size[1] // 16

    D = features_video.shape[-1]

    features_video = features_video.reshape(
        T, H_patch, W_patch, D
    )

    return features_video
