#!/usr/bin/env python3
"""
FormWave — Step 1: Download & Clip YouTube Videos
==================================================
Downloads exercise videos from YouTube using yt-dlp, then clips each
video into fixed-length segments and organises them into:

    data/{exercise}/{camera}/{split}/videos/clip_XXXX.mp4

Usage
-----
  pip install yt-dlp
  python pipeline/step1_download.py
  python pipeline/step1_download.py --exercise squat --camera FRONT --max_videos 20
"""

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Video sources: curated YouTube search terms per exercise + camera angle
# Add more URLs or search terms as needed.
# ─────────────────────────────────────────────────────────────────────────────

# Format: (exercise_name, camera_angle, youtube_search_query)
# yt-dlp will pull the top N results from each query.
EXERCISE_SOURCES = [
    # ── Push-Up ────────────────────────────────────────────────────────────
    ("push_up",   "FRONT", "correct push up form tutorial front view"),
    ("push_up",   "SIDE",  "push up side view form check"),
    ("push_up",   "SIDE",  "push up form mistakes side view"),

    # ── Squat ──────────────────────────────────────────────────────────────
    ("squat",     "FRONT", "barbell squat front view correct form"),
    ("squat",     "SIDE",  "squat side view form tutorial"),
    ("squat",     "SIDE",  "squat depth mistake side view"),

    # ── Deadlift ───────────────────────────────────────────────────────────
    ("deadlift",  "SIDE",  "deadlift side view correct form tutorial"),
    ("deadlift",  "SIDE",  "deadlift form mistakes analysis"),

    # ── Overhead Press ─────────────────────────────────────────────────────
    ("ohp",       "FRONT", "overhead press front view form tutorial"),
    ("ohp",       "SIDE",  "overhead press side view analysis"),

    # ── Barbell Row ────────────────────────────────────────────────────────
    ("barbell_row", "SIDE", "barbell row side view form tutorial"),
    ("barbell_row", "SIDE", "barbell row mistakes side view"),

    # ── Bicep Curl ─────────────────────────────────────────────────────────
    ("curl",       "FRONT", "bicep curl front view form check"),
    ("curl",       "SIDE",  "bicep curl cheating form side view"),
]

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# clip duration in seconds (each video → multiple clips of this length)
CLIP_DURATION_S = 8
# max simultaneous downloads per query
MAX_PER_QUERY   = 5


def check_deps():
    for cmd in ["yt-dlp", "ffmpeg"]:
        r = subprocess.run(["which", cmd], capture_output=True)
        if r.returncode != 0:
            print(f"[ERROR] '{cmd}' not found. Install with:")
            if cmd == "yt-dlp":
                print("  pip install yt-dlp")
            else:
                print("  brew install ffmpeg  (macOS)")
            sys.exit(1)
    print("[OK] yt-dlp and ffmpeg found.")


def download_video(query: str, out_dir: Path, max_results: int) -> list[Path]:
    """Download top N YouTube videos matching query into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "yt-dlp",
        f"ytsearch{max_results}:{query}",        # search YouTube
        "--format", "bestvideo[height<=720]+bestaudio/best[height<=720]",
        "--merge-output-format", "mp4",
        "--output", str(out_dir / "%(id)s.%(ext)s"),
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "--restrict-filenames",
    ]

    print(f"  Searching: '{query}' (top {max_results})")
    subprocess.run(cmd, check=False)

    return sorted(out_dir.glob("*.mp4"))


def split_into_clips(
    video_path: Path,
    out_dir: Path,
    clip_id_start: int,
    clip_dur: int = CLIP_DURATION_S,
) -> list[Path]:
    """Use ffmpeg to cut video into fixed-length clips."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Get video duration
    probe = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            str(video_path),
        ],
        capture_output=True, text=True,
    )
    try:
        info     = json.loads(probe.stdout)
        duration = float(info["format"]["duration"])
    except Exception:
        duration = 60.0   # fallback

    clips = []
    start = 0
    clip_n = clip_id_start

    while start + clip_dur <= duration:
        out_path = out_dir / f"clip_{clip_n:05d}.mp4"
        cmd = [
            "ffmpeg", "-y",
            "-ss",    str(start),
            "-i",     str(video_path),
            "-t",     str(clip_dur),
            "-c",     "copy",        # no re-encode — fast
            "-an",                   # drop audio
            str(out_path),
            "-loglevel", "quiet",
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode == 0 and out_path.exists():
            clips.append(out_path)
            clip_n += 1
        start += clip_dur

    return clips


def assign_splits(clips: list[Path]) -> dict[str, list[Path]]:
    """Randomly assign clips to train/val/test."""
    random.shuffle(clips)
    n     = len(clips)
    n_tr  = int(n * SPLIT_RATIOS["train"])
    n_val = int(n * SPLIT_RATIOS["val"])
    return {
        "train": clips[:n_tr],
        "val":   clips[n_tr : n_tr + n_val],
        "test":  clips[n_tr + n_val :],
    }


def run(args):
    data_root = Path(args.data_dir)
    raw_dir   = data_root / "_raw_downloads"

    # Filter sources if exercise / camera specified
    sources = EXERCISE_SOURCES
    if args.exercise:
        sources = [s for s in sources if s[0] == args.exercise.lower()]
    if args.camera:
        sources = [s for s in sources if s[1] == args.camera.upper()]

    if not sources:
        print("[ERROR] No matching sources found. Check --exercise and --camera args.")
        sys.exit(1)

    check_deps()

    all_stats = []
    global_clip_id = 1

    for exercise, camera, query in sources:
        print(f"\n{'='*60}")
        print(f"  Exercise: {exercise} | Camera: {camera}")
        print(f"{'='*60}")

        raw_exercise_dir = raw_dir / exercise / camera
        raw_exercise_dir.mkdir(parents=True, exist_ok=True)

        # 1. Download videos
        downloaded = download_video(
            query, raw_exercise_dir,
            max_results=min(args.max_videos, MAX_PER_QUERY),
        )
        print(f"  Downloaded {len(downloaded)} video(s)")

        if not downloaded:
            print("  [WARN] No videos downloaded for this query. Skipping.")
            continue

        # 2. Clip each video into segments
        all_clips = []
        for vid in downloaded:
            clips = split_into_clips(vid, raw_exercise_dir / "clips",
                                     global_clip_id, CLIP_DURATION_S)
            global_clip_id += len(clips)
            all_clips.extend(clips)
            print(f"  {vid.name} → {len(clips)} clips")

        if not all_clips:
            print("  [WARN] No clips extracted. Skipping.")
            continue

        # 3. Assign splits and copy into final structure
        splits = assign_splits(all_clips)
        for split_name, split_clips in splits.items():
            dest_dir = data_root / exercise / camera / split_name / "videos"
            dest_dir.mkdir(parents=True, exist_ok=True)
            for clip in split_clips:
                dest = dest_dir / clip.name
                clip.rename(dest)

        n_total = len(all_clips)
        print(f"\n  Organised {n_total} clips:")
        for sp, sc in splits.items():
            print(f"    {sp:<6} {len(sc):>4} clips")

        all_stats.append({
            "exercise": exercise, "camera": camera,
            "downloaded_videos": len(downloaded),
            "total_clips": n_total,
        })

    # Summary
    print("\n" + "="*60)
    print("  Step 1 Complete — Download & Clip Summary")
    print("="*60)
    for s in all_stats:
        print(f"  {s['exercise']:<15} {s['camera']:<6} | "
              f"{s['downloaded_videos']} videos → {s['total_clips']} clips")

    print(f"\n  Data root: {data_root}")
    print("  Run Step 2 next:  python pipeline/step2_extract_poses.py")


def parse_args():
    p = argparse.ArgumentParser(description="FormWave Step 1: Download YouTube videos")
    p.add_argument("--data_dir",    default="./data",         help="Root data dir")
    p.add_argument("--exercise",    default=None,             help="Filter by exercise (e.g. squat)")
    p.add_argument("--camera",      default=None,             help="Filter by camera (e.g. SIDE)")
    p.add_argument("--max_videos",  type=int, default=5,      help="Max videos per query (default: 5)")
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)
    run(args)
