#!/usr/bin/env python3
import json
import cv2
import argparse
import numpy as np
from pathlib import Path

# COCO connection pairs for skeleton drawing
SKELETON_CONNECTIONS = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # Arms
    (5, 11), (6, 12), (11, 12),              # Torso
    (11, 13), (13, 15), (12, 14), (14, 16)   # Legs
]

def visualize_from_json(video_path, json_path, output_path):
    # 1. Load data
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    kpts = np.array(data['keypoints']) # [T, 17, 2]
    # These are normalized. We need to un-normalize if we want to overlay on original video,
    # OR we just draw on a blank canvas. 
    # BUT the user wants to see the video.
    # The extraction script centered keypoints around hip and scaled by torso.
    # To truly overlay on original video, we'd need the raw keypoints before normalization.
    # If the JSON doesn't have raw keypoints, we'll draw the normalized skeleton on a side panel.
    
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # We'll create a side-by-side view: [Original | Skeleton]
    out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w*2, h))
    
    print(f"Generating visualization: {output_path}")
    
    frame_idx = 0
    while cap.isOpened() and frame_idx < len(kpts):
        ret, frame = cap.read()
        if not ret: break
        
        # Create skeleton canvas
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Draw normalized skeleton
        # Center of canvas
        cx, cy = w // 2, h // 2
        scale = h // 3 # scale torso units to pixels
        
        f_kpts = kpts[frame_idx]
        
        # Draw joints
        for j in range(len(f_kpts)):
            kx, ky = f_kpts[j]
            # normalized kpts are centered at hip (0,0)
            px = int(cx + kx * scale)
            py = int(cy + ky * scale)
            cv2.circle(canvas, (px, py), 4, (0, 255, 0), -1)
            
        # Draw bones
        for start_idx, end_idx in SKELETON_CONNECTIONS:
            sx, sy = f_kpts[start_idx]
            ex, ey = f_kpts[end_idx]
            p1 = (int(cx + sx * scale), int(cy + sy * scale))
            p2 = (int(cx + ex * scale), int(cy + ey * scale))
            cv2.line(canvas, p1, p2, (255, 255, 255), 2)

        # Add metric text overlay (e.g. Back Angle)
        if "back_trajectory" in data:
            angle = data["back_trajectory"][frame_idx]
            cv2.putText(canvas, f"Back Angle: {angle:.1f}", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        if "knee_angle_trajectory" in data:
            angle = data["knee_angle_trajectory"][frame_idx]
            cv2.putText(canvas, f"Knee Angle: {angle:.1f}", (20, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        # Combine side-by-side
        combined = np.hstack((frame, canvas))
        out.write(combined)
        frame_idx += 1
        
    cap.release()
    out.release()
    print("[OK] Video saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--json", required=True)
    parser.add_argument("--out", default="comparison.mp4")
    args = parser.parse_args()
    visualize_from_json(args.video, args.json, args.out)
