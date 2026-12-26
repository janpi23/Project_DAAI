import numpy as np
def metrics_2D(positions_gt,positions_estimated,occlusion_gt,occlusion_estimated):
    """
    Compute the metrics for 2D Tracking.

    Args:
        positions_gt (np.ndarray): Ground truth positions of shape (num_frames, num_points, 2).
        position_estimated (np.ndarray): Estimated positions of shape (num_frames, num_points, 2).
        occlusion_gt (np.ndarray): Occlusion ground truth of shape (num_frames, num_points).
        occlusion_estimated (np.ndarray): Estimated occlusion of shape (num_frames, num_points).

    Returns:
        Occlusion Accuracy (float): The accuracy of occlusion estimation.
        Position Accuracy (list): A list containing position accuracy for different thresholds and the average.
        Average Jaccard (float): The average Jaccard index.
    """
    N_Frames=positions_gt.shape[0]

    #Occlusion accuracy (OA): 

    OA=np.mean(occlusion_gt==occlusion_estimated)

    #Position Accuracy (PA):

    # We define a function to compute position accuracy for a given threshold of number of pixels.
    def compute_position_accuracy(positions_gt, positions_estimated, occlusion_gt, occlusion_estimated,treshold):
        valid_mask = (occlusion_gt == 0) & (occlusion_estimated == 0)
        if np.sum(valid_mask) == 0:
            return 0.0
        distance = np.linalg.norm(positions_gt[valid_mask] - positions_estimated[valid_mask], axis=1)
        PA_tresh = np.mean(distance < threshold)  # Example threshold for position accuracy
        return PA_tresh
    
    #Average Jaccard Index(AJ)
    
    def compute_jaccard(positions_gt, positions_estimated, occlusion_gt, occlusion_estimated,threshold):
 
        # Convert occlusion into visibility
        visible_gt = ~np.asarray(occlusion_gt, dtype=bool)
        visible_est = ~np.asarray(occlusion_estimated, dtype=bool)

        # Euclidean distance
        distance = np.linalg.norm(positions_gt - positions_estimated,axis=-1)

        # True positives
        tp = visible_gt & visible_est & (distance<threshold)
        # False negatives
        fn = visible_gt & ((~visible_est) | (distance >= threshold))
        # False positives
        fp = (~visible_gt) & visible_est

        # Jaccard
        denominator = (np.sum(tp) + np.sum(fn) + np.sum(fp))

        if denominator == 0:
            AJ = 1.0
        else:
            AJ = np.sum(tp) / denominator

        return AJ

    thresholds=[1,2,4,8,16]
    PA_vect=[]
    AJ_vect=[]

    for threshold in thresholds:
        PA=compute_position_accuracy(positions_gt, positions_estimated, occlusion_gt, occlusion_estimated,threshold)
        AJ=compute_jaccard(positions_gt, positions_estimated, occlusion_gt, occlusion_estimated,threshold)

        AJ_vect.append(AJ)
        PA_vect.append(PA)

    AJ_avg=np.mean(AJ_vect)
    AJ_vect.append(AJ_avg)
    PA_avg=np.mean(PA_vect)
    PA_vect.append(PA_avg)



    return [OA,PA_vect,AJ_vect]
