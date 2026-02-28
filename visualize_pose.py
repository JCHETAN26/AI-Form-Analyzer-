#!/usr/bin/env python3
"""
MMPose Visualization Utility
===========================
This script runs MMPose inference on a specific video and saves the 
visualized output (with skeleton overlay) to a folder.
"""

import argparse
from pathlib import Path
import sys

# Add root to sys.path
SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

def run_visualization(video_path, output_dir):
    try:
        from mmpose.apis import MMPoseInferencer
    except ImportError:
        print("[ERROR] MMPose is not installed in this environment.")
        print("Please ensure you are in the correct conda environment where MMPose is installed.")
        return

    print(f"Initializing MMPose Inferencer...")
    # Using the same models as in step2_extract_poses.py
    inferencer = MMPoseInferencer(
        pose2d="rtmpose-m_8xb256-420e_coco-256x192",
        det_model="rtmdet-nano_8xb32-100e_coco-obj365-person-235e",
        device="cpu" # Change to "cuda" if you have a GPU
    )

    print(f"Processing video: {video_path}")
    print(f"Saving visualization to: {output_dir}")
    
    # Run inference with visualization enabled
    # out_dir will contain the visualized video
    result_generator = inferencer(
        str(video_path),
        out_dir=str(output_dir),
        vis_out_dir=str(output_dir), # Specifically for visualization
        show=False,
        draw_heatmap=False,
        draw_bbox=True
    )

    # Consume the generator to run the process
    for _ in result_generator:
        pass

    print(f"\n[OK] Done! Check the '{output_dir}/visualizations' folder for the result.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize MMPose skeleton on a video")
    parser.add_argument("video", help="Path to the mp4 video file")
    parser.add_argument("--out", default="./outputs/visualized", help="Directory to save output")
    
    args = parser.parse_args()
    
    video = Path(args.video)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    
    run_visualization(video, out)
