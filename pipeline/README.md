# FormWave Pipeline — Full Usage Guide

## What Gets Built

```
YouTube Videos
      │
      ▼  Step 1 — yt-dlp + ffmpeg
data/{exercise}/{camera}/{split}/videos/clip_XXXX.mp4
      │
      ▼  Step 2 — MMDet + MMPose
data/{exercise}/{camera}/{split}/annotations/clip_XXXX.json
  {trajectory, legs_trajectory, arm_Trajectory, core_, keypoints...}
      │
      ▼  Step 3 — Wave Physics + Gemini
outputs/train_wave_alpaca.json   ← LLM training data ✅
outputs/val_wave_alpaca.json
outputs/test_wave_alpaca.json
outputs/annotation_log.jsonl     ← audit trail
```

---

## Install Dependencies

```bash
# Core
pip install yt-dlp opencv-python scipy numpy

# Gemini
pip install google-generativeai

# MMPose (preferred — best accuracy)
pip install openmim
mim install mmcv
mim install mmdet
mim install mmpose

# MediaPipe (fallback — easier install)
pip install mediapipe
```

---

## Step 1 — Download YouTube Videos

```bash
python pipeline/step1_download.py

# Options
python pipeline/step1_download.py \
  --data_dir   ./data      \   # where to save
  --exercise   squat        \   # filter: squat / push_up / deadlift / ohp / curl
  --camera     SIDE         \   # filter: FRONT / SIDE / BACK
  --max_videos 10               # videos per search query
```

**What it does:**
- Searches YouTube for each exercise + camera angle query
- Downloads top N videos (720p max, no audio)
- Cuts each video into 8-second clips
- Assigns clips to train/val/test (70/15/15 split)
- Saves to `data/{exercise}/{camera}/{split}/videos/clip_XXXXX.mp4`

---

## Step 2 — Extract Poses

```bash
python pipeline/step2_extract_poses.py

# Options
python pipeline/step2_extract_poses.py \
  --data_dir       ./data   \
  --skip_existing           \   # don't reprocess already-done clips
  --save_keypoints          \   # also save raw [T,17,2] array (large files)
  --verbose                     # show full error traces
```

**What it does:**
- For every `clip_XXXXX.mp4`, runs:
  - **MMDet** → person bounding box per frame
  - **MMPose** (RTMPose-M) → 17 COCO keypoints + confidence scores
  - Falls back to **MediaPipe** if MMPose not installed
- Filters low-confidence keypoints (< 0.3) via interpolation
- Scale-normalises: torso length = 1.0 unit (invariant across body sizes)
- Applies **Savitzky-Golay smoothing** (removes jitter, preserves shape)
- Extracts 4 body-segment signals:

| Field | Signal | Used for |
|---|---|---|
| `trajectory` | Hip midpoint vertical Y | Primary rep cycle |
| `legs_trajectory` | Mean knee Y | Squat/push-up depth |
| `arm_Trajectory` | Mean wrist Y | Press/curl amplitude |
| `core_` | Shoulder → hip vertical distance | Torso extension/lean |

- Saves `clip_XXXXX.json` (see schema below)

### Annotation JSON Schema
```json
{
  "video_id":        "clip_00042",
  "exercise":        "squat",
  "CAMERA_POSITION": "SIDE",
  "expert":          false,
  "video":           "clip_00042.mp4",
  "fps":             30.0,
  "n_frames":        240,
  "confidence":      [[17 values per frame]],
  "trajectory":      [0.82, 0.80, ...],
  "legs_trajectory": [0.91, 0.88, ...],
  "arm_Trajectory":  [0.60, 0.61, ...],
  "core_":           [0.45, 0.44, ...],
  "error_rate":      [],
  "LANGUAGE":        ""
}
```

---

## Step 3 — Annotate with Gemini + Build LLM Dataset

```bash
export GEMINI_API_KEY="your-key-here"

python annotate_with_gemini.py \
  --data_dir  ./data      \
  --model     gemini-2.0-flash

# Test first with 20 clips and no API calls:
python annotate_with_gemini.py --data_dir ./data --dry_run --max_clips 20
```

**What it does:**
- Reads each `clip_XXXXX.json`
- Runs **BiomechanicalWaveExtractor** → grade, efficiency, damping, frequency
- Builds a structured biomechanics prompt and calls **Gemini**
- Gemini returns: `"The person's hips rise too early during the ascent..."`
- Saves the annotation as `LANGUAGE` field
- Generates **5 Alpaca training examples** per clip:
  1. Form annotation (Gemini output as target)
  2. Energy efficiency analysis
  3. Tempo and rhythm description
  4. Movement control / damping assessment
  5. Comprehensive form report

---

## Full Pipeline (One-Liner)

```bash
# Set your key
export GEMINI_API_KEY="your-key"

# Run all steps
python pipeline/step1_download.py --max_videos 10 && \
python pipeline/step2_extract_poses.py --skip_existing && \
python annotate_with_gemini.py --data_dir ./data
```

---

## Output Format (Alpaca)

Each training example:
```json
{
  "instruction": "Analyze the exercise form in this Squat clip and describe what the person is doing incorrectly.",
  "input":  "Video: clip_00042 | Exercise: Squat | Camera: SIDE | Performer: Non-expert\nWave quality grade: C | Error timestamps: [[1.2, 2.8]]",
  "output": "The person's hips rise before their chest during the ascent phase, indicating a good-morning squat error. The damping ratio of 0.41 shows underdamped movement with momentum compensation.",
  "system": "You are FormWave, an expert AI biomechanics coach..."
}
```

---

## Folder Structure After Running

```
files (1)/
├── pipeline/
│   ├── step1_download.py
│   └── step2_extract_poses.py
├── annotate_with_gemini.py
├── wave_physics_network.py
├── data/
│   ├── squat/
│   │   └── SIDE/
│   │       ├── train/
│   │       │   ├── videos/       clip_00001.mp4 ...
│   │       │   └── annotations/  clip_00001.json ...
│   │       ├── val/
│   │       └── test/
│   ├── push_up/
│   ├── deadlift/
│   └── ohp/
└── outputs/
    ├── train_wave_alpaca.json   ← feed to train_wave_unsloth.py
    ├── val_wave_alpaca.json
    ├── test_wave_alpaca.json
    ├── annotation_log.jsonl
    └── annotated/              ← enriched clip JSONs with LANGUAGE + wave features
```
