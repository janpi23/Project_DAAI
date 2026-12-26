
import cv2
import numpy as np
from pathlib import Path


def save_tracking_video(
    video,
    points_gt,
    points_pred,
    output_path,
    occlusion_gt=None,
    occlusion_pred=None,
    fps=15,
    radius=5
):
    """
    Save a video with Ground Truth and predicted tracking points.

    Parameters
    ----------
    video : ndarray
        Original video, shape (T, H, W, 3), RGB or BGR.
    points_gt : ndarray
        Ground Truth tracks, shape (N, T, 2), in pixel coordinates.
    points_pred : ndarray
        Predicted tracks, shape (N, T, 2), in pixel coordinates.
    output_path : str
        Output video path (.mp4).
    occlusion_gt : ndarray, optional
        GT occlusion mask, shape (N, T).
        True = occluded.
    occlusion_pred : ndarray, optional
        Predicted occlusion mask, shape (N, T).
        True = occluded.
    fps : int
        Output video frame rate.
    radius : int
        Radius of the tracking points.
    """

    T, H, W, C = video.shape

    # Check dimensions
    assert points_gt.shape == points_pred.shape
    assert points_gt.shape == (points_gt.shape[0], T, 2)

    N = points_gt.shape[0]

    # Create output directory if necessary
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    if not writer.isOpened():
        raise RuntimeError("Could not open video writer.")

    for t in range(T):

        # Copy original frame
        frame = video[t].copy()

        # Convert normalized image to uint8 if necessary
        if frame.max() <= 1.0:
            frame = (frame * 255).clip(0, 255).astype(np.uint8)
        else:
            frame = frame.clip(0, 255).astype(np.uint8)

        # Convert RGB to BGR for OpenCV
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        for i in range(N):

            # Ground Truth visibility
            gt_visible = (
                occlusion_gt is None or not occlusion_gt[i, t]
            )

            # Predicted visibility
            pred_visible = (
                occlusion_pred is None or not occlusion_pred[i, t]
            )

            # Draw Ground Truth point (GREEN)
            if gt_visible:
                x, y = np.round(points_gt[i, t]).astype(int)

                if 0 <= x < W and 0 <= y < H:
                    cv2.circle(
                        frame, (x, y), radius,
                        (0, 255, 0), -1
                    )

            # Draw predicted point (RED)
            if pred_visible:
                x, y = np.round(points_pred[i, t]).astype(int)

                if 0 <= x < W and 0 <= y < H:
                    cv2.circle(
                        frame, (x, y), radius,
                        (0, 0, 255), -1
                    )

        # Add frame number
        cv2.putText(
            frame,
            f"Frame: {t}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        writer.write(frame)

    writer.release()

    print(f"Video saved successfully: {output_path}")
