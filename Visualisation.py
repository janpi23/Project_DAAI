from save_vid import save_tracking_video



for video in dataset:

    #Extracting the data :

    video_name = video
    video_data = dataset[video_name]
    video = video_data["video"]
    query_points = video_data["query_points"]
    occlusion_gt = video_data["occlusion_gt"]




    #Evaluating the baselines : 


    # VGGT :
    
    save_tracking_video(
        video=video,
        points_gt=gt_tracks,
        points_pred=pred_tracks_VGGT,
        output_path="results/VGGT_tracking.mp4",
        occlusion_gt=occlusion_gt,
        occlusion_pred=occlusion_estimated_VGGT,
        fps=10)
    
    # D4RT :
    save_tracking_video(
            video=video,
            points_gt=gt_tracks,
            points_pred=pred_tracks_D4RT,
            output_path="results/D4RT_tracking.mp4",
            occlusion_gt=occlusion_gt,
            occlusion_pred=occlusion_estimated_D4RT,
            fps=10)
    # LK :

    save_tracking_video(
                video=video,
                points_gt=gt_tracks,
                points_pred=pred_tracks_LK,
                output_path="results/LK_tracking.mp4",
                occlusion_gt=occlusion_gt,
                occlusion_pred=occlusion_estimated_LK,
                fps=10)
    
    # Dino v3 feature similarity :
    save_tracking_video(
                video=video,
                points_gt=gt_tracks,
                points_pred=pred_tracks_DinoV3Feature,
                output_path="results/DinoV3Feature_tracking.mp4",
                occlusion_gt=occlusion_gt,
                occlusion_pred=occlusion_estimated_DinoV3Feature,
                fps=10)
    # Dino v3 prototyped-based similarity :

    save_tracking_video(
                video=video,
                points_gt=gt_tracks,
                points_pred=pred_tracks_DinoV3Prototype,
                output_path="results/DinoV3Prototype_tracking.mp4",
                occlusion_gt=occlusion_gt,
                occlusion_pred=occlusion_estimated_DinoV3Prototype,
                fps=10)
    
    # LK + DINOv3 : 
    save_tracking_video(
                video=video,
                points_gt=gt_tracks,
                points_pred=pred_tracks_LKDinoV3,
                output_path="results/LKDinoV3_tracking.mp4",
                occlusion_gt=occlusion_gt,
                occlusion_pred=occlusion_estimated_LKDinoV3,
                fps=10)
    
    # DINOv3 + Constant Velocity:
    save_tracking_video(
                video=video,
                points_gt=gt_tracks,
                points_pred=pred_tracks_DINOv3Velocity,
                output_path="results/DINOv3ConstantVelocity_tracking.mp4",
                occlusion_gt=occlusion_gt,
                occlusion_pred=occlusion_estimated_DINOv3Velocity,
                fps=10)

    
    # CoTracker3 :
    save_tracking_video(
                video=video,
                points_gt=gt_tracks,
                points_pred=pred_tracks_CoTracker3,
                output_path="results/CoTracker3.mp4",
                occlusion_gt=occlusion_gt,
                occlusion_pred=occlusion_estimated_CoTracker3,
                fps=10)



return metrics_table