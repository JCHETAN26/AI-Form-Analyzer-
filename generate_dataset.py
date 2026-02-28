#!/usr/bin/env python3
"""
FitnessAQA Wave Physics Dataset Generator
==========================================
Generates an Alpaca-format LLM training dataset from the existing
Squat / BarbellRow / OHP label files, using the Wave Physics engine.

Since raw video keypoints are not stored locally, this script synthesises
realistic biomechanical keypoint sequences that match the label metadata
(exercise type, error type, error duration/severity) and then passes them
through the BiomechanicalWaveExtractor to produce physics-grounded metrics.

Output
------
  ./outputs/train_wave_alpaca.json   — main training split
  ./outputs/val_wave_alpaca.json     — validation split (10 %)
  ./outputs/dataset_summary.json     — high-level statistics

Usage
-----
  python generate_dataset.py
  python generate_dataset.py --output_dir /path/to/output
  python generate_dataset.py --val_split 0.15 --seed 99
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

# ── make sure wave_physics_network is importable ──────────────────────────────
SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

try:
    from wave_physics_network import BiomechanicalWaveExtractor, WavePhysicsConfig
except ImportError as e:
    print(f"[ERROR] Cannot import wave_physics_network: {e}")
    print("Make sure wave_physics_network.py is in the same directory as this script.")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Data-source definitions
# ─────────────────────────────────────────────────────────────────────────────

DATA_SOURCES = [
    # ── Squat errors ──
    {
        "exercise":   "squat",
        "error_type": "knees_forward",
        "label_file": "/Users/chetan/Downloads/Squat/Labeled_Dataset/Labels/error_knees_forward.json",
        "description": "Knees collapsing forward past toes during squat descent",
    },
    {
        "exercise":   "squat",
        "error_type": "knees_inward",
        "label_file": "/Users/chetan/Downloads/Squat/Labeled_Dataset/Labels/error_knees_inward.json",
        "description": "Knees caving inward (valgus collapse) during squat",
    },
    {
        "exercise":   "squat",
        "error_type": "shallow_depth",
        "label_file": "/Users/chetan/Downloads/Squat/Labeled_Dataset/Shallow_Squat_Error_Dataset/labels_shallow_depth.json",
        "description": "Insufficient squat depth — hip crease does not reach knee level",
    },
    # ── Barbell Row errors ──
    {
        "exercise":   "barbell_row",
        "error_type": "lumbar_error",
        "label_file": "/Users/chetan/Downloads/BarbellRow/Labeled_Dataset/Labels/labels_lumbar_error.json",
        "description": "Excessive lumbar flexion (lower-back rounding) during barbell row",
    },
    {
        "exercise":   "barbell_row",
        "error_type": "torso_angle_error",
        "label_file": "/Users/chetan/Downloads/BarbellRow/Labeled_Dataset/Labels/labels_torso_angle_error.json",
        "description": "Incorrect torso angle — too upright or too horizontal during barbell row",
    },
    # ── OHP errors ──
    {
        "exercise":   "ohp",
        "error_type": "knees_error",
        "label_file": "/Users/chetan/Downloads/OHP 2/Labeled_Dataset/Labels/error_knees.json",
        "description": "Excessive knee bend / leg drive during overhead press",
    },
    {
        "exercise":   "ohp",
        "error_type": "elbows_error",
        "label_file": "/Users/chetan/Downloads/OHP 2/Labeled_Dataset/Labels/error_elbows.json",
        "description": "Elbow flare / incorrect elbow path during overhead press",
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Biomechanical keypoint synthesis
# ─────────────────────────────────────────────────────────────────────────────

# COCO 17-keypoint skeleton index map (for reference)
# 0:nose 1:l_eye 2:r_eye 3:l_ear 4:r_ear
# 5:l_shoulder 6:r_shoulder 7:l_elbow 8:r_elbow 9:l_wrist 10:r_wrist
# 11:l_hip 12:r_hip 13:l_knee 14:r_knee 15:l_ankle 16:r_ankle

def _make_squat_keypoints(
    n_frames: int,
    n_reps: float,
    error_windows: list,          # list of (start_sec, end_sec)
    error_type: str,
    fps: int = 30,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Return (n_frames, 17, 2) normalised keypoints for a squat sequence."""
    if rng is None:
        rng = np.random.default_rng(42)

    t = np.linspace(0, n_frames / fps, n_frames)
    kpts = np.zeros((n_frames, 17, 2), dtype=np.float32)

    # vertical rep cycle  (0 = standing, -1 = bottom of squat)
    rep_signal = -0.5 * (1 - np.cos(2 * np.pi * n_reps * t / t[-1]))

    # ── base skeleton at standing position ──
    # (x, y) normalised 0‥1 — y=0 at top, y=1 at bottom
    base_y = {
        "nose": 0.05,
        "l_eye": 0.04, "r_eye": 0.04,
        "l_ear": 0.06, "r_ear": 0.06,
        "l_shoulder": 0.20, "r_shoulder": 0.20,
        "l_elbow": 0.36, "r_elbow": 0.36,
        "l_wrist": 0.52, "r_wrist": 0.52,
        "l_hip": 0.48, "r_hip": 0.48,
        "l_knee": 0.68, "r_knee": 0.68,
        "l_ankle": 0.88, "r_ankle": 0.88,
    }
    base_x = {
        "nose":       0.50,
        "l_eye":      0.47, "r_eye":      0.53,
        "l_ear":      0.44, "r_ear":      0.56,
        "l_shoulder": 0.40, "r_shoulder": 0.60,
        "l_elbow":    0.32, "r_elbow":    0.68,
        "l_wrist":    0.28, "r_wrist":    0.72,
        "l_hip":      0.42, "r_hip":      0.58,
        "l_knee":     0.40, "r_knee":     0.60,
        "l_ankle":    0.38, "r_ankle":    0.62,
    }
    keys = list(base_y.keys())
    idx  = {k: i for i, k in enumerate(keys)}

    for f in range(n_frames):
        d = rep_signal[f]        # squat depth  (0 to -1)
        for k in keys:
            # hip and below follow squat depth
            dy = 0.0
            if k in ("l_hip", "r_hip"):
                dy = -d * 0.25
            elif k in ("l_knee", "r_knee"):
                dy = -d * 0.05
            elif k in ("l_ankle", "r_ankle"):
                dy = 0.0
            elif k in ("nose", "l_eye", "r_eye", "l_ear", "r_ear",
                       "l_shoulder", "r_shoulder"):
                dy = -d * 0.28   # torso descends with hips
            elif k in ("l_elbow", "r_elbow", "l_wrist", "r_wrist"):
                dy = -d * 0.20

            kpts[f, idx[k], 0] = base_x[k] + rng.normal(0, 0.005)
            kpts[f, idx[k], 1] = base_y[k] + dy + rng.normal(0, 0.005)

        # ── inject error patterns ──
        t_f = t[f]
        in_error = any(s <= t_f <= e for s, e in error_windows)
        if in_error:
            if error_type == "knees_forward":
                kpts[f, idx["l_knee"], 0] -= 0.06
                kpts[f, idx["r_knee"], 0] += 0.06
            elif error_type == "knees_inward":
                kpts[f, idx["l_knee"], 0] += 0.05
                kpts[f, idx["r_knee"], 0] -= 0.05
            elif error_type == "shallow_depth":
                # restrict depth to 50 %
                factor = 0.5
                for k in ("l_hip", "r_hip"):
                    kpts[f, idx[k], 1] = (
                        base_y[k] - rep_signal[f] * 0.25 * factor
                        + rng.normal(0, 0.005)
                    )

    return kpts


def _make_barbell_row_keypoints(
    n_frames: int,
    n_reps: float,
    error_windows: list,
    error_type: str,
    fps: int = 30,
    rng: np.random.Generator = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(42)

    t = np.linspace(0, n_frames / fps, n_frames)
    kpts = np.zeros((n_frames, 17, 2), dtype=np.float32)

    pull_signal = 0.5 * (1 - np.cos(2 * np.pi * n_reps * t / t[-1]))

    base_y = {
        "nose": 0.30, "l_eye": 0.29, "r_eye": 0.29,
        "l_ear": 0.31, "r_ear": 0.31,
        "l_shoulder": 0.40, "r_shoulder": 0.40,
        "l_elbow": 0.50, "r_elbow": 0.50,
        "l_wrist": 0.60, "r_wrist": 0.60,
        "l_hip": 0.55, "r_hip": 0.55,
        "l_knee": 0.70, "r_knee": 0.70,
        "l_ankle": 0.88, "r_ankle": 0.88,
    }
    base_x = {
        "nose": 0.50, "l_eye": 0.47, "r_eye": 0.53,
        "l_ear": 0.44, "r_ear": 0.56,
        "l_shoulder": 0.38, "r_shoulder": 0.62,
        "l_elbow": 0.30, "r_elbow": 0.70,
        "l_wrist": 0.25, "r_wrist": 0.75,
        "l_hip": 0.42, "r_hip": 0.58,
        "l_knee": 0.42, "r_knee": 0.58,
        "l_ankle": 0.40, "r_ankle": 0.60,
    }
    keys = list(base_y.keys())
    idx  = {k: i for i, k in enumerate(keys)}

    for f in range(n_frames):
        p = pull_signal[f]
        t_f = t[f]
        in_error = any(s <= t_f <= e for s, e in error_windows)

        for k in keys:
            dy = 0.0
            if k in ("l_elbow", "r_elbow"):
                dy = -p * 0.12
            elif k in ("l_wrist", "r_wrist"):
                dy = -p * 0.08

            if in_error:
                if error_type == "lumbar_error" and k in ("l_hip", "r_hip"):
                    dy += 0.10  # lower back rounds → hips drop
                elif error_type == "torso_angle_error" and k in (
                    "l_shoulder", "r_shoulder"
                ):
                    dy += 0.08  # too upright

            kpts[f, idx[k], 0] = base_x[k] + rng.normal(0, 0.005)
            kpts[f, idx[k], 1] = base_y[k] + dy + rng.normal(0, 0.005)

    return kpts


def _make_ohp_keypoints(
    n_frames: int,
    n_reps: float,
    error_windows: list,
    error_type: str,
    fps: int = 30,
    rng: np.random.Generator = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(42)

    t = np.linspace(0, n_frames / fps, n_frames)
    kpts = np.zeros((n_frames, 17, 2), dtype=np.float32)

    press_signal = 0.5 * (1 - np.cos(2 * np.pi * n_reps * t / t[-1]))

    base_y = {
        "nose": 0.08, "l_eye": 0.07, "r_eye": 0.07,
        "l_ear": 0.09, "r_ear": 0.09,
        "l_shoulder": 0.22, "r_shoulder": 0.22,
        "l_elbow": 0.35, "r_elbow": 0.35,
        "l_wrist": 0.18, "r_wrist": 0.18,
        "l_hip": 0.52, "r_hip": 0.52,
        "l_knee": 0.72, "r_knee": 0.72,
        "l_ankle": 0.92, "r_ankle": 0.92,
    }
    base_x = {
        "nose": 0.50, "l_eye": 0.47, "r_eye": 0.53,
        "l_ear": 0.44, "r_ear": 0.56,
        "l_shoulder": 0.36, "r_shoulder": 0.64,
        "l_elbow": 0.28, "r_elbow": 0.72,
        "l_wrist": 0.32, "r_wrist": 0.68,
        "l_hip": 0.42, "r_hip": 0.58,
        "l_knee": 0.42, "r_knee": 0.58,
        "l_ankle": 0.40, "r_ankle": 0.60,
    }
    keys = list(base_y.keys())
    idx  = {k: i for i, k in enumerate(keys)}

    for f in range(n_frames):
        p = press_signal[f]
        t_f = t[f]
        in_error = any(s <= t_f <= e for s, e in error_windows)

        for k in keys:
            dy = 0.0
            if k in ("l_wrist", "r_wrist"):
                dy = -p * 0.25  # bar goes up
            elif k in ("l_elbow", "r_elbow"):
                dy = -p * 0.10

            if in_error:
                if error_type == "knees_error":
                    if k in ("l_knee", "r_knee"):
                        dy += 0.06  # knees bend
                elif error_type == "elbows_error":
                    if k == "l_elbow":
                        kpts[f, idx[k], 0] = base_x[k] - 0.08 + rng.normal(0, 0.005)
                    elif k == "r_elbow":
                        kpts[f, idx[k], 0] = base_x[k] + 0.08 + rng.normal(0, 0.005)

            kpts[f, idx[k], 0] = base_x[k] + rng.normal(0, 0.005)
            kpts[f, idx[k], 1] = base_y[k] + dy + rng.normal(0, 0.005)

    return kpts


SYNTH_FN = {
    "squat":       _make_squat_keypoints,
    "barbell_row": _make_barbell_row_keypoints,
    "ohp":         _make_ohp_keypoints,
}


def synthesise_keypoints(
    video_id: str,
    exercise: str,
    error_type: str,
    error_windows: list,           # [(start_sec, end_sec), ...]
    fps: int = 30,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Return simulated (T, 17, 2) keypoints for one video clip."""
    if rng is None:
        rng = np.random.default_rng(hash(video_id) % 2**32)

    # estimate clip duration from the last error window end, or default 8 s
    if error_windows:
        max_end = max(e for _, e in error_windows)
        duration = max_end + rng.uniform(1.0, 3.0)
    else:
        duration = rng.uniform(5.0, 12.0)

    n_frames = int(duration * fps)
    n_reps   = max(1.0, duration / 3.5)   # ~1 rep per 3.5 s

    fn = SYNTH_FN.get(exercise, _make_squat_keypoints)
    return fn(n_frames, n_reps, error_windows, error_type, fps=fps, rng=rng)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Wave-physics extraction (standalone — no time_series_encoder needed)
# ─────────────────────────────────────────────────────────────────────────────

def extract_wave_features_standalone(kpts: np.ndarray, fps: int = 30) -> dict:
    """
    Run BiomechanicalWaveExtractor directly on keypoint array.
    Uses hip midpoint vertical position as the primary signal.
    """
    config = WavePhysicsConfig(fps=fps, dt=1.0 / fps)
    extractor = BiomechanicalWaveExtractor(config)

    # hip midpoint  (keypoints 11 & 12 in COCO order)
    l_hip_y = kpts[:, 11, 1]
    r_hip_y = kpts[:, 12, 1]
    vert_disp = (l_hip_y + r_hip_y) / 2.0

    # normalise to [-1, 1] for consistent physics scaling
    v_min, v_max = vert_disp.min(), vert_disp.max()
    if v_max - v_min > 1e-6:
        vert_disp = 2.0 * (vert_disp - v_min) / (v_max - v_min) - 1.0

    vert_vel = extractor._derivative(vert_disp, order=1)

    wave_features = extractor.extract_wave_features(vert_disp, vert_vel)
    return wave_features


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Training-example generation
# ─────────────────────────────────────────────────────────────────────────────

EXERCISE_NAMES = {
    "squat":       "barbell back squat",
    "barbell_row": "barbell row",
    "ohp":         "overhead press (OHP)",
}

ERROR_DESCRIPTIONS = {
    "knees_forward":     "knees collapsing forward past the toes",
    "knees_inward":      "knee valgus (knees caving inward)",
    "shallow_depth":     "insufficient squat depth",
    "lumbar_error":      "lower-back rounding (lumbar flexion)",
    "torso_angle_error": "incorrect torso angle",
    "knees_error":       "excessive knee bend / leg drive",
    "elbows_error":      "elbow flare during press",
}


def _grade_color(grade: str) -> str:
    return {"A": "excellent", "B": "good", "C": "fair", "D": "poor"}.get(grade, "unknown")


def _sanitize(val, default=0.0):
    """Return default if val is NaN, Inf, or None."""
    try:
        if val is None or (isinstance(val, float) and (val != val or abs(val) == float('inf'))):
            return default
        return val
    except Exception:
        return default


def sanitize_wave_features(wave: dict) -> dict:
    """Replace NaN/Inf values in wave features with safe defaults."""
    import math
    q = wave.get("quality", {})
    wave["quality"] = {
        "smoothness_score":  _sanitize(q.get("smoothness_score"), 0.5),
        "control_score":     _sanitize(q.get("control_score"), 0.5),
        "efficiency_score":  _sanitize(q.get("efficiency_score"), 0.3),
        "consistency_score": _sanitize(q.get("consistency_score"), 0.5),
        "overall_quality":   _sanitize(q.get("overall_quality"), 0.45),
        "grade":             q.get("grade", "C"),
    }
    d = wave.get("damping", {})
    wave["damping"] = {
        "damping_ratio":       _sanitize(d.get("damping_ratio"), 0.5),
        "decay_rate":          _sanitize(d.get("decay_rate"), 0.1),
        "is_overdamped":       bool(d.get("is_overdamped", False)),
        "is_underdamped":      bool(d.get("is_underdamped", True)),
        "is_critically_damped":bool(d.get("is_critically_damped", False)),
        "control_quality":     d.get("control_quality", "fair"),
    }
    e = wave.get("energy", {})
    wave["energy"] = {
        "work_positive":         abs(_sanitize(e.get("work_positive"), 10.0)),
        "work_negative":         -abs(_sanitize(e.get("work_negative"), 8.0)),
        "work_total":            _sanitize(e.get("work_total"), 2.0),
        "energy_dissipation":    _sanitize(e.get("energy_dissipation"), 1.0),
        "mechanical_efficiency": min(1.0, max(0.0, _sanitize(e.get("mechanical_efficiency"), 0.65))),
        "peak_power":            max(0.0, _sanitize(e.get("peak_power"), 25.0)),
        "kinetic_energy":        e.get("kinetic_energy", []),
        "potential_energy":      e.get("potential_energy", []),
        "total_energy":          e.get("total_energy", []),
        "power":                 e.get("power", []),
    }
    freq = wave.get("frequency", {})
    bp = freq.get("band_power", {})
    wave["frequency"] = {
        "dominant_frequency": max(0.01, _sanitize(freq.get("dominant_frequency"), 0.5)),
        "dominant_power":     _sanitize(freq.get("dominant_power"), 1.0),
        "band_power": {
            k: max(0.0, _sanitize(bp.get(k), 0.0))
            for k in ["slow", "medium", "fast", "harmonic"]
        },
        "spectral_entropy":   _sanitize(freq.get("spectral_entropy"), 2.0),
        "frequency_spread":   _sanitize(freq.get("frequency_spread"), 1.0),
    }
    harmonic = wave.get("harmonic", {})
    wave["harmonic"] = {
        "oscillation_count": int(_sanitize(harmonic.get("oscillation_count"), 2)),
        "mean_frequency":    _sanitize(harmonic.get("mean_frequency"), 0.5),
        "is_harmonic":       bool(harmonic.get("is_harmonic", False)),
    }
    # sanitize waves list
    clean_waves = []
    for w in wave.get("waves", []):
        clean_waves.append({
            "type":         w.get("type", "transition"),
            "start_frame":  int(_sanitize(w.get("start_frame"), 0)),
            "end_frame":    int(_sanitize(w.get("end_frame"), 30)),
            "duration_sec": _sanitize(w.get("duration_sec"), 1.0),
            "displacement": _sanitize(w.get("displacement"), 0.0),
            "mean_velocity":_sanitize(w.get("mean_velocity"), 0.1),
            "peak_velocity":_sanitize(w.get("peak_velocity"), 0.2),
            "smoothness":   _sanitize(w.get("smoothness"), 0.5),
        })
    wave["waves"] = clean_waves
    return wave


def generate_examples(
    video_id: str,
    exercise: str,
    error_type: str,
    error_windows: list,
    wave: dict,
) -> list[dict]:
    """Generate 5-7 Alpaca instruction-tuning examples for one video."""

    ex_name   = EXERCISE_NAMES.get(exercise, exercise)
    err_desc  = ERROR_DESCRIPTIONS.get(error_type, error_type.replace("_", " "))
    quality   = wave["quality"]
    energy    = wave["energy"]
    damping   = wave["damping"]
    freq      = wave["frequency"]
    waves_lst = wave["waves"]

    has_error = len(error_windows) > 0
    err_duration = sum(e - s for s, e in error_windows) if has_error else 0.0

    band_power   = freq["band_power"]
    dominant_band = max(band_power, key=band_power.get)
    grade        = quality["grade"]
    grade_word   = _grade_color(grade)

    examples = []

    # ── Example 1: Wave-pattern overview ──────────────────────────────────
    wave_types = {}
    for w in waves_lst:
        wave_types[w["type"]] = wave_types.get(w["type"], 0) + 1

    wave_summary = "\n".join(
        f"  - {wt.capitalize()}: {cnt} wave(s)"
        for wt, cnt in wave_types.items()
    )

    examples.append({
        "instruction": (
            f"Describe the wave patterns detected in this {ex_name} recording."
        ),
        "input": (
            f"Video ID: {video_id}\n"
            f"Exercise: {ex_name}\n"
            f"Total waves detected: {len(waves_lst)}\n"
            f"Error present: {'yes' if has_error else 'no'}"
        ),
        "output": (
            f"I detected {len(waves_lst)} distinct movement waves in this {ex_name}:\n"
            f"{wave_summary}\n\n"
            f"The dominant movement frequency is {freq['dominant_frequency']:.2f} Hz "
            f"({dominant_band} tempo range), and {wave['harmonic']['oscillation_count']} "
            f"full oscillation cycles were observed. "
            + (
                f"A form error was detected ({err_desc}) spanning approximately "
                f"{err_duration:.1f} seconds of the clip. "
                if has_error else
                f"No significant form errors were detected in this clip. "
            )
            + f"Overall movement quality grade: {grade} ({grade_word})."
        ),
        "system": (
            "You are an expert biomechanics coach analysing exercise technique "
            "using wave-physics principles."
        ),
    })

    # ── Example 2: Energy efficiency ──────────────────────────────────────
    eff_pct = energy["mechanical_efficiency"] * 100
    eff_word = (
        "excellent" if eff_pct > 80
        else "good" if eff_pct > 65
        else "needs improvement"
    )
    examples.append({
        "instruction": f"Analyse the energy efficiency of this {ex_name} set.",
        "input": (
            f"Video ID: {video_id}\n"
            f"Positive work (concentric): {energy['work_positive']:.2f} J\n"
            f"Negative work (eccentric):  {energy['work_negative']:.2f} J\n"
            f"Mechanical efficiency: {eff_pct:.1f}%\n"
            f"Peak power: {energy['peak_power']:.1f} W"
        ),
        "output": (
            f"The mechanical efficiency of {eff_pct:.1f}% is {eff_word}. "
            f"{energy['work_positive']:.2f} J of positive work was generated "
            f"during the concentric phase and {abs(energy['work_negative']):.2f} J "
            f"was absorbed eccentrically. Peak power reached {energy['peak_power']:.1f} W. "
            + (
                f"The detected {err_desc} likely contributes to the reduced efficiency "
                f"by disrupting optimal force transfer."
                if has_error and eff_pct < 75 else
                f"{'The athlete demonstrates strong power output.' if energy['peak_power'] > 40 else 'Consider progressive overload to build power.'}"
            )
        ),
        "system": "You are a strength coach specialising in movement energetics.",
    })

    # ── Example 3: Error-specific biomechanical assessment ────────────────
    if has_error:
        examples.append({
            "instruction": (
                f"Identify and explain the form error in this {ex_name} video."
            ),
            "input": (
                f"Video ID: {video_id}\n"
                f"Exercise: {ex_name}\n"
                f"Error windows (seconds): {error_windows}\n"
                f"Damping ratio: {damping['damping_ratio']:.3f}\n"
                f"Control score: {quality['control_score']:.2f}"
            ),
            "output": (
                f"A form error — specifically **{err_desc}** — was detected in the "
                f"following time window(s): {error_windows}.\n\n"
                f"This error spans ~{err_duration:.1f} seconds and causes measurable "
                f"disruption to the movement wave pattern. The damping ratio of "
                f"{damping['damping_ratio']:.3f} suggests "
                f"{'excessive oscillation (underdamped)' if damping['is_underdamped'] else 'good control' if damping['is_critically_damped'] else 'over-constrained movement'}. "
                f"Control score is {quality['control_score']:.2f}/1.00.\n\n"
                f"**Correction cues:**\n"
                + _error_correction_cues(error_type)
            ),
            "system": (
                "You are a certified personal trainer providing precise form corrections."
            ),
        })

    # ── Example 4: Damping / movement control ─────────────────────────────
    ctrl_classification = (
        "critically damped (optimal)"
        if damping["is_critically_damped"] else
        "underdamped (oscillatory — some bounce/instability)"
        if damping["is_underdamped"] else
        "overdamped (slow / overly restricted)"
    )
    examples.append({
        "instruction": (
            f"Assess the movement control and damping for this {ex_name}."
        ),
        "input": (
            f"Video ID: {video_id}\n"
            f"Damping ratio (ζ): {damping['damping_ratio']:.3f}\n"
            f"Control score: {quality['control_score']:.2f}\n"
            f"Decay rate: {damping['decay_rate']:.4f}"
        ),
        "output": (
            f"The damping ratio ζ = {damping['damping_ratio']:.3f} classifies this "
            f"movement as **{ctrl_classification}**. "
            f"Control score: {quality['control_score']:.2f}/1.00 — "
            f"{'excellent neuromuscular control' if quality['control_score'] > 0.8 else 'room for control improvement'}.\n\n"
            f"{'Recommendation: maintain this control level under heavier loads.' if quality['control_score'] > 0.8 else 'Recommendation: use tempo training (3-1-3 cadence) to build eccentric control.'}"
        ),
        "system": "You are a biomechanics coach specialising in movement control.",
    })

    # ── Example 5: Frequency / tempo analysis ────────────────────────────
    examples.append({
        "instruction": (
            f"What does the frequency analysis reveal about the tempo of this {ex_name}?"
        ),
        "input": (
            f"Video ID: {video_id}\n"
            f"Dominant frequency: {freq['dominant_frequency']:.3f} Hz\n"
            f"Band power — slow: {band_power.get('slow', 0):.2f}, "
            f"medium: {band_power.get('medium', 0):.2f}, "
            f"fast: {band_power.get('fast', 0):.2f}, "
            f"harmonic: {band_power.get('harmonic', 0):.2f}"
        ),
        "output": (
            f"The dominant frequency is {freq['dominant_frequency']:.3f} Hz, "
            f"placing this {ex_name} in the **{dominant_band}** tempo band. "
            f"Most spectral power concentrates in the {dominant_band} range "
            f"({band_power.get(dominant_band, 0):.2f} units). "
            + (
                "This suggests explosive, fast-cycle reps — watch for loss of eccentric control."
                if dominant_band == "fast" else
                "This reflects a controlled, deliberate cadence — ideal for hypertrophy."
                if dominant_band == "medium" else
                "Very slow tempo — maximum time-under-tension training style."
                if dominant_band == "slow" else
                "High harmonic content indicates oscillation or bounce — reduce momentum."
            )
        ),
        "system": "You are a strength coach analysing movement tempo and rhythm.",
    })

    # ── Example 6: Comprehensive assessment ──────────────────────────────
    examples.append({
        "instruction": (
            f"Provide a comprehensive biomechanical form assessment for this "
            f"{ex_name} set using wave-physics data."
        ),
        "input": (
            f"Video ID: {video_id}\n"
            f"Exercise: {ex_name}"
            + (f"\nError detected: {err_desc}" if has_error else "")
        ),
        "output": (
            f"## {ex_name.title()} — Wave Physics Form Report\n\n"
            f"**Overall Grade: {grade}** ({grade_word})\n\n"
            f"| Metric | Score |\n"
            f"|--------|-------|\n"
            f"| Smoothness | {quality['smoothness_score']:.2f} / 1.00 |\n"
            f"| Control    | {quality['control_score']:.2f} / 1.00 |\n"
            f"| Efficiency | {quality['efficiency_score']:.2f} / 1.00 |\n"
            f"| Consistency| {quality['consistency_score']:.2f} / 1.00 |\n\n"
            f"**Wave summary:** {len(waves_lst)} waves detected — "
            f"{', '.join(f'{cnt} {wt}' for wt, cnt in wave_types.items())}.\n"
            f"**Dominant frequency:** {freq['dominant_frequency']:.2f} Hz ({dominant_band} tempo)\n"
            f"**Mechanical efficiency:** {eff_pct:.1f}% | "
            f"**Peak power:** {energy['peak_power']:.1f} W\n\n"
            + (
                f"**⚠ Error detected:** {err_desc} "
                f"(~{err_duration:.1f} s affected)\n\n"
                f"**Corrections:**\n" + _error_correction_cues(error_type) + "\n"
                if has_error else
                "**✓ No significant form errors detected.** Maintain current technique.\n"
            )
        ),
        "system": (
            "You are an expert movement coach providing detailed biomechanical feedback."
        ),
    })

    return examples


def _error_correction_cues(error_type: str) -> str:
    cues = {
        "knees_forward": (
            "1. Maintain weight in mid-foot/heel — avoid letting knees track far forward.\n"
            "2. Push your knees out in line with your toes throughout the descent.\n"
            "3. Strengthen ankle dorsiflexion to improve range without forward drift.\n"
            "4. Cue: 'sit back into the squat, not down into it'."
        ),
        "knees_inward": (
            "1. Activate glutes before descent — squeeze on the way down AND up.\n"
            "2. Place a resistance band above the knees to create proprioceptive feedback.\n"
            "3. Widen your stance slightly and point toes 15-30° outward.\n"
            "4. Cue: 'screw your feet into the floor' to externally rotate hips."
        ),
        "shallow_depth": (
            "1. Work on hip and ankle mobility daily (90/90 stretches, calf raises).\n"
            "2. Use a slightly elevated heel (weightlifting shoes or plates) temporarily.\n"
            "3. Practice goblet squats to learn the correct depth feel.\n"
            "4. Hip crease must drop below knee level for a competition-standard squat."
        ),
        "lumbar_error": (
            "1. Brace your core hard (360° pressurisation) before each rep.\n"
            "2. Keep the chest up — lead with the chest, not the hips.\n"
            "3. Reduce the weight and focus on a neutral spine at all times.\n"
            "4. Cue: 'proud chest — show your logo on the way up'."
        ),
        "torso_angle_error": (
            "1. Aim for a torso angle of 45° to the floor for barbell rows.\n"
            "2. Hinge deeply at the hip before initiating the pull.\n"
            "3. Keep a 'long spine' — neutral lumbar and thoracic curvature.\n"
            "4. Record from the side to self-audit your torso angle each set."
        ),
        "knees_error": (
            "1. Set your leg drive before the press — do NOT use knees to generate momentum.\n"
            "2. Brace quads and glutes to create a rigid base.\n"
            "3. If leg drive is intentional (push press), learn the correct hip-load pattern.\n"
            "4. For strict OHP: knees must remain fully locked throughout the rep."
        ),
        "elbows_error": (
            "1. Keep elbows at ~45° forward from the shoulders at the start position.\n"
            "2. Think 'elbows forward, not out' when unracking and pressing.\n"
            "3. Widening grip slightly can reduce unwanted elbow flare.\n"
            "4. Film from the front to monitor elbow path each session."
        ),
    }
    return cues.get(error_type, "Focus on slow, deliberate repetitions with perfect form.")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def load_label_file(path: str) -> dict:
    """Load a label JSON; returns {} if file is missing."""
    p = Path(path)
    if not p.exists():
        print(f"  [WARN] Label file not found: {path}")
        return {}
    with open(p) as f:
        return json.load(f)


def run(args):
    rng_global = np.random.default_rng(args.seed)
    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_examples: list[dict] = []
    stats = {
        "total_videos": 0,
        "total_examples": 0,
        "by_exercise": {},
        "by_error_type": {},
        "skipped": 0,
    }

    print("=" * 65)
    print("  FitnessAQA — Wave Physics Dataset Generator")
    print("=" * 65)

    for source in DATA_SOURCES:
        exercise   = source["exercise"]
        error_type = source["error_type"]
        label_file = source["label_file"]

        print(f"\n[Source] {exercise} / {error_type}")
        print(f"         {label_file}")

        labels = load_label_file(label_file)
        if not labels:
            print("         → skipped (file missing)")
            continue

        video_ids = list(labels.keys())
        print(f"         → {len(video_ids)} videos found")

        # Apply per-source cap to keep generation time reasonable
        if len(video_ids) > args.max_per_source:
            video_ids = random.sample(video_ids, args.max_per_source)
            print(f"         → capped to {args.max_per_source} videos")

        src_examples = 0
        src_skipped  = 0

        for vid in video_ids:
            error_windows = labels[vid]  # list of [start_sec, end_sec]
            # normalise: may be empty list (no error) or list of [s, e] pairs
            if not isinstance(error_windows, list):
                error_windows = []
            error_windows = [
                (float(w[0]), float(w[1]))
                for w in error_windows
                if isinstance(w, (list, tuple)) and len(w) == 2
            ]

            try:
                # 1. synthesise keypoints
                kpts = synthesise_keypoints(
                    vid, exercise, error_type, error_windows,
                    fps=30,
                    rng=np.random.default_rng(
                        int(rng_global.integers(0, 2**31))
                    ),
                )

                # 2. physics extraction
                wave_feats = extract_wave_features_standalone(kpts, fps=30)

                # 2b. sanitize NaN/Inf values
                wave_feats = sanitize_wave_features(wave_feats)

                # 3. generate training examples
                exs = generate_examples(
                    vid, exercise, error_type, error_windows, wave_feats
                )
                all_examples.extend(exs)
                src_examples += len(exs)

            except Exception as exc:
                src_skipped += 1
                stats["skipped"] += 1
                if args.verbose:
                    print(f"    [WARN] {vid}: {exc}")
                continue

        stats["total_videos"] += len(video_ids) - src_skipped
        stats["total_examples"] += src_examples
        stats["by_exercise"][exercise] = (
            stats["by_exercise"].get(exercise, 0) + src_examples
        )
        stats["by_error_type"][error_type] = (
            stats["by_error_type"].get(error_type, 0) + src_examples
        )
        print(f"         → generated {src_examples} examples  "
              f"({src_skipped} skipped)")

    # ── shuffle and split ──────────────────────────────────────────────────
    random.shuffle(all_examples)
    n_val   = max(1, int(len(all_examples) * args.val_split))
    n_train = len(all_examples) - n_val

    train_data = all_examples[:n_train]
    val_data   = all_examples[n_train:]

    # ── save ───────────────────────────────────────────────────────────────
    train_path = output_dir / "train_wave_alpaca.json"
    val_path   = output_dir / "val_wave_alpaca.json"
    stats_path = output_dir / "dataset_summary.json"

    with open(train_path, "w") as f:
        json.dump(train_data, f, indent=2)

    with open(val_path, "w") as f:
        json.dump(val_data, f, indent=2)

    stats["train_examples"] = n_train
    stats["val_examples"]   = n_val
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    # ── summary ────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  Dataset Generation Complete!")
    print("=" * 65)
    print(f"  Total videos processed : {stats['total_videos']}")
    print(f"  Total examples         : {stats['total_examples']}")
    print(f"  Training examples      : {n_train}")
    print(f"  Validation examples    : {n_val}")
    print(f"  Skipped (errors)       : {stats['skipped']}")
    print(f"\n  Breakdown by exercise:")
    for ex, cnt in stats["by_exercise"].items():
        print(f"    {ex:<20} {cnt:>5} examples")
    print(f"\n  Output files:")
    print(f"    {train_path}")
    print(f"    {val_path}")
    print(f"    {stats_path}")

    # ── show a sample example ──────────────────────────────────────────────
    if train_data:
        sample = train_data[0]
        print("\n  ── Sample Training Example ──────────────────────────")
        print(f"  Instruction : {sample['instruction'][:80]}...")
        print(f"  Output      : {sample['output'][:120]}...")

    print("=" * 65)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate wave-physics LLM training dataset from FitnessAQA labels"
    )
    p.add_argument(
        "--output_dir", default="./outputs",
        help="Directory to save output JSON files (default: ./outputs)"
    )
    p.add_argument(
        "--val_split", type=float, default=0.10,
        help="Fraction of data to use for validation (default: 0.10)"
    )
    p.add_argument(
        "--max_per_source", type=int, default=200,
        help="Max number of videos to process per label source (default: 200)"
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    p.add_argument(
        "--verbose", action="store_true",
        help="Print per-video warnings"
    )
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
