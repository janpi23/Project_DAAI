
import cv2
import numpy as np


def lucas_kanade(
    video,
    query_points,
    win_size=(21, 21),
    max_level=3,
    max_iterations=30,
    epsilon=0.01
):
    """
    Pyramidal Lucas-Kanade point tracking.

    Parameters
    ----------
    video : np.ndarray
        Video of shape [T, H, W, 3], RGB or BGR.

    query_points : np.ndarray
        Initial points of shape [N, 2], in pixel coordinates (x, y).

    win_size : tuple
        LK search window size.

    max_level : int
        Maximum pyramid level.

    max_iterations : int
        Maximum number of iterations.

    epsilon : float
        Convergence criterion.

    Returns
    -------
    pred_tracks : np.ndarray
        Predicted positions [T, N, 2].

    pred_visibility : np.ndarray
        Predicted visibility [T, N].
        True = visible, False = invisible.
    """

    T, H, W, C = video.shape
    N = len(query_points)

    # Convert video frames to grayscale
    gray_frames = []

    for frame in video:
        frame = np.asarray(frame, dtype=np.uint8)

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_RGB2GRAY
        )

        gray_frames.append(gray)

    # Initialize output arrays
    pred_tracks = np.zeros((T, N, 2), dtype=np.float32)
    pred_visibility = np.zeros((T, N), dtype=bool)

    # Initial positions
    points = np.asarray(
        query_points,
        dtype=np.float32
    ).reshape(-1, 1, 2)

    pred_tracks[0] = points[:, 0, :]
    pred_visibility[0] = True

    # LK parameters
    lk_params = dict(
        winSize=win_size,
        maxLevel=max_level,
        criteria=(
            cv2.TERM_CRITERIA_EPS |
            cv2.TERM_CRITERIA_COUNT,
            max_iterations,
            epsilon
        )
    )

    # All points are initially active
    active = np.ones(N, dtype=bool)

    # Sequential tracking
    for t in range(1, T):

        if not np.any(active):
            break

        previous_frame = gray_frames[t - 1]
        current_frame = gray_frames[t]

        # Track only points that have not been lost
        old_points = points[active]

        new_points, status, error = (
            cv2.calcOpticalFlowPyrLK(
                previous_frame,
                current_frame,
                old_points,
                None,
                **lk_params
            )
        )

        # Identify successful tracks
        status = status.reshape(-1).astype(bool)

        active_indices = np.where(active)[0]

        successful_indices = active_indices[status]

        # Update positions of successful points
        points[successful_indices] = new_points[status]

        # Failed points are considered invisible
        active[active_indices[~status]] = False

        # Store predictions
        pred_tracks[t, active] = points[active, 0, :]
        pred_visibility[t, active] = True

        # Keep last known position for lost points
        pred_tracks[t, ~active] = pred_tracks[t-1, ~active]

    return pred_tracks, pred_visibility
