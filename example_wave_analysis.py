#!/usr/bin/env python3
"""
Quick Start Example: Wave Physics Analysis

Demonstrates how to:
1. Load pose data
2. Extract wave physics features
3. Visualize results
4. Generate coaching insights

Author: FitnessAQA Capstone
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

try:
    from wave_physics_network import (
        encode_with_wave_physics,
        BiomechanicalWaveExtractor,
        WavePhysicsConfig
    )
except ImportError:
    print("Error: wave_physics_network.py not found in path")
    print("Make sure wave_physics_network.py is in the same directory")
    exit(1)


def visualize_wave_analysis(result: dict, save_path: str = None):
    """Create comprehensive visualization of wave analysis."""
    
    wave_physics = result["wave_physics"]
    basic_features = result["basic_features"]
    
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle("Biomechanical Wave Analysis", fontsize=16, fontweight='bold')
    
    # ── Plot 1: Energy Flow ──
    ax = axes[0, 0]
    energy = wave_physics["energy"]
    E_k = np.array(energy["kinetic_energy"])
    E_p = np.array(energy["potential_energy"])
    E_total = np.array(energy["total_energy"])
    
    t = np.arange(len(E_k)) / 30.0  # Assuming 30 fps
    
    ax.plot(t, E_k, label="Kinetic", linewidth=2)
    ax.plot(t, E_p, label="Potential", linewidth=2)
    ax.plot(t, E_total, label="Total", linewidth=2, linestyle='--')
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Energy (J)")
    ax.set_title(f"Energy Flow (Efficiency: {energy['mechanical_efficiency']:.1%})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # ── Plot 2: Power Output ──
    ax = axes[0, 1]
    power = np.array(energy["power"])
    ax.plot(t, power, color='red', linewidth=2)
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.fill_between(t, 0, power, where=(power > 0), alpha=0.3, 
                     color='green', label='Positive (Concentric)')
    ax.fill_between(t, 0, power, where=(power < 0), alpha=0.3, 
                     color='blue', label='Negative (Eccentric)')
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Power (W)")
    ax.set_title(f"Instantaneous Power (Peak: {energy['peak_power']:.1f} W)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # ── Plot 3: Wave Patterns ──
    ax = axes[1, 0]
    position = basic_features["vertical_displacement"]
    ax.plot(t, position, linewidth=2, color='purple')
    
    # Highlight wave segments
    waves = wave_physics["waves"]
    for wave in waves:
        start = wave["start_frame"] / 30.0
        end = wave["end_frame"] / 30.0
        color = {'concentric': 'green', 'eccentric': 'blue', 
                'transition': 'orange'}.get(wave['type'], 'gray')
        ax.axvspan(start, end, alpha=0.2, color=color, 
                  label=wave['type'] if wave == waves[0] else "")
    
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Vertical Position (normalized)")
    ax.set_title(f"Wave Patterns ({len(waves)} detected)")
    ax.grid(True, alpha=0.3)
    
    # ── Plot 4: Frequency Spectrum ──
    ax = axes[1, 1]
    freq_data = wave_physics["frequency"]
    band_power = freq_data["band_power"]
    
    bands = list(band_power.keys())
    powers = list(band_power.values())
    colors = ['blue', 'green', 'orange', 'red']
    
    bars = ax.bar(bands, powers, color=colors, alpha=0.7)
    ax.set_ylabel("Power")
    ax.set_title(f"Frequency Band Power (Dominant: {freq_data['dominant_frequency']:.2f} Hz)")
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}', ha='center', va='bottom')
    
    # ── Plot 5: Damping Analysis ──
    ax = axes[2, 0]
    damping = wave_physics["damping"]
    
    # Create damping visualization
    damping_ratio = damping["damping_ratio"]
    categories = ["Overdamped\n(>1.0)", "Critical\n(~1.0)", "Underdamped\n(<1.0)"]
    values = [1.0 if damping_ratio > 1.0 else 0,
              1.0 if 0.9 <= damping_ratio <= 1.1 else 0,
              1.0 if damping_ratio < 1.0 and damping_ratio > 0.1 else 0]
    
    colors_damp = ['red', 'green', 'yellow']
    ax.barh(categories, values, color=colors_damp, alpha=0.7)
    ax.axvline(0.5, color='black', linestyle='--', linewidth=2)
    ax.set_xlim(0, 1.2)
    ax.set_title(f"Damping Classification (ζ = {damping_ratio:.3f})")
    ax.text(0.6, 1, f"Control: {damping['control_quality']}", 
            fontsize=12, fontweight='bold')
    
    # ── Plot 6: Quality Scorecard ──
    ax = axes[2, 1]
    quality = wave_physics["quality"]
    
    metrics = ["Smoothness", "Control", "Efficiency", "Consistency", "Overall"]
    scores = [
        quality["smoothness_score"],
        quality["control_score"],
        quality["efficiency_score"],
        quality["consistency_score"],
        quality["overall_quality"]
    ]
    
    # Color code by grade
    grade_colors = {'A': 'green', 'B': 'lightgreen', 'C': 'yellow', 'D': 'red'}
    grade = quality["grade"]
    bar_color = grade_colors.get(grade, 'gray')
    
    bars = ax.barh(metrics, scores, color=bar_color, alpha=0.7)
    ax.set_xlim(0, 1.0)
    ax.axvline(0.7, color='orange', linestyle='--', alpha=0.5, label='Good threshold')
    ax.axvline(0.85, color='green', linestyle='--', alpha=0.5, label='Excellent threshold')
    ax.set_title(f"Quality Assessment (Grade: {grade})")
    ax.legend(loc='lower right', fontsize=8)
    
    # Add score labels
    for i, (metric, score) in enumerate(zip(metrics, scores)):
        ax.text(score + 0.02, i, f'{score:.2f}', va='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nVisualization saved to {save_path}")
    else:
        plt.show()


def generate_text_report(result: dict) -> str:
    """Generate a detailed text report of the analysis."""
    
    wave_physics = result["wave_physics"]
    basic_features = result["basic_features"]
    metadata = result["metadata"]
    
    report = []
    report.append("=" * 70)
    report.append(" BIOMECHANICAL WAVE ANALYSIS REPORT")
    report.append("=" * 70)
    report.append("")
    
    # ── Video Info ──
    report.append("VIDEO INFORMATION")
    report.append("-" * 70)
    report.append(f"  Duration: {basic_features['summary']['duration_sec']:.1f} seconds")
    report.append(f"  Total Frames: {basic_features['summary']['total_frames']}")
    report.append(f"  Repetitions: {len(basic_features['reps'])}")
    report.append("")
    
    # ── Wave Patterns ──
    waves = wave_physics["waves"]
    report.append(f"WAVE PATTERNS ({len(waves)} detected)")
    report.append("-" * 70)
    
    wave_counts = {}
    for wave in waves:
        wave_counts[wave['type']] = wave_counts.get(wave['type'], 0) + 1
    
    for wave_type, count in wave_counts.items():
        report.append(f"  {wave_type.capitalize()}: {count} waves")
    
    report.append("")
    report.append("  Top 3 Waves:")
    for i, wave in enumerate(waves[:3], 1):
        report.append(f"    {i}. {wave['type'].upper()}")
        report.append(f"       Duration: {wave['duration_sec']:.2f}s")
        report.append(f"       Mean Velocity: {wave['mean_velocity']:.3f} m/s")
        report.append(f"       Peak Velocity: {wave['peak_velocity']:.3f} m/s")
        report.append(f"       Smoothness: {wave['smoothness']:.3f}")
    report.append("")
    
    # ── Energy Analysis ──
    energy = wave_physics["energy"]
    report.append("ENERGY ANALYSIS")
    report.append("-" * 70)
    report.append(f"  Work Positive (Concentric): {energy['work_positive']:.2f} J")
    report.append(f"  Work Negative (Eccentric): {energy['work_negative']:.2f} J")
    report.append(f"  Total Work: {energy['work_total']:.2f} J")
    report.append(f"  Energy Dissipation: {energy['energy_dissipation']:.2f} J")
    report.append(f"  Mechanical Efficiency: {energy['mechanical_efficiency']:.1%}")
    report.append(f"  Peak Power: {energy['peak_power']:.1f} W")
    report.append("")
    
    # ── Frequency Analysis ──
    freq = wave_physics["frequency"]
    report.append("FREQUENCY ANALYSIS")
    report.append("-" * 70)
    report.append(f"  Dominant Frequency: {freq['dominant_frequency']:.2f} Hz")
    report.append(f"  Spectral Entropy: {freq['spectral_entropy']:.3f}")
    report.append("")
    report.append("  Band Power Distribution:")
    for band, power in freq["band_power"].items():
        report.append(f"    {band.capitalize()}: {power:.2f}")
    report.append("")
    
    # ── Damping Characteristics ──
    damping = wave_physics["damping"]
    report.append("DAMPING & CONTROL")
    report.append("-" * 70)
    report.append(f"  Damping Ratio: {damping['damping_ratio']:.3f}")
    report.append(f"  Decay Rate: {damping['decay_rate']:.4f}")
    report.append(f"  Classification: ", end="")
    if damping['is_critically_damped']:
        report.append("Critically Damped (OPTIMAL)")
    elif damping['is_overdamped']:
        report.append("Overdamped (too slow)")
    elif damping['is_underdamped']:
        report.append("Underdamped (oscillatory)")
    else:
        report.append("Normal")
    report.append(f"  Control Quality: {damping['control_quality'].upper()}")
    report.append("")
    
    # ── Quality Assessment ──
    quality = wave_physics["quality"]
    report.append("QUALITY ASSESSMENT")
    report.append("-" * 70)
    report.append(f"  Overall Grade: {quality['grade']}")
    report.append(f"  Overall Score: {quality['overall_quality']:.2f} / 1.00")
    report.append("")
    report.append("  Component Scores:")
    report.append(f"    Smoothness: {quality['smoothness_score']:.2f}")
    report.append(f"    Control: {quality['control_score']:.2f}")
    report.append(f"    Efficiency: {quality['efficiency_score']:.2f}")
    report.append(f"    Consistency: {quality['consistency_score']:.2f}")
    report.append("")
    
    # ── Recommendations ──
    report.append("COACHING RECOMMENDATIONS")
    report.append("-" * 70)
    
    if quality['overall_quality'] > 0.85:
        report.append("  ✓ Excellent technique! Maintain current form.")
    else:
        if quality['smoothness_score'] < 0.7:
            report.append("  → Focus on smoother transitions between phases")
            report.append("     - Slow down tempo for better control")
            report.append("     - Eliminate jerky movements")
        
        if quality['control_score'] < 0.7:
            report.append("  → Improve movement control")
            report.append("     - Practice eccentric-only reps (5s lowering)")
            report.append("     - Add pause holds at peak positions")
        
        if quality['efficiency_score'] < 0.7:
            report.append("  → Enhance mechanical efficiency")
            report.append("     - Minimize horizontal body swing")
            report.append("     - Reduce momentum, increase muscle force")
        
        if quality['consistency_score'] < 0.7:
            report.append("  → Work on rep-to-rep consistency")
            report.append("     - Use a metronome for tempo control")
            report.append("     - Focus on identical movement patterns")
    
    report.append("")
    report.append("=" * 70)
    
    return "\n".join(report)


def main():
    print("=" * 70)
    print(" Wave Physics Analysis - Quick Start Example")
    print("=" * 70)
    print()
    
    # Load sample data
    data_path = Path("./data/pullup_analysis.json")
    
    if not data_path.exists():
        print(f"Error: Sample data not found at {data_path}")
        print("Please ensure pullup_analysis.json exists in ./data/")
        return
    
    print(f"Loading data from {data_path}...")
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    keypoints = np.array(data["raw_keypoints"])
    video_id = data.get("video_id", "pullup.mp4")
    
    print(f"  Video: {video_id}")
    print(f"  Frames: {keypoints.shape[0]}")
    print(f"  Keypoints: {keypoints.shape[1]}")
    print()
    
    # Run wave physics analysis
    print("Running wave physics analysis...")
    result = encode_with_wave_physics(keypoints)
    print("  ✓ Analysis complete!")
    print()
    
    # Generate text report
    report = generate_text_report(result)
    print(report)
    
    # Save report
    output_dir = Path("./outputs")
    output_dir.mkdir(exist_ok=True)
    
    report_path = output_dir / f"wave_report_{video_id.replace('.mp4', '')}.txt"
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"\n✓ Report saved to {report_path}")
    
    # Save full analysis JSON
    json_path = output_dir / f"wave_analysis_{video_id.replace('.mp4', '')}.json"
    
    # Convert numpy arrays to lists for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        else:
            return obj
    
    with open(json_path, 'w') as f:
        json.dump(convert_numpy(result), f, indent=2)
    print(f"✓ Full analysis saved to {json_path}")
    
    # Generate visualization
    viz_path = output_dir / f"wave_visualization_{video_id.replace('.mp4', '')}.png"
    print(f"\nGenerating visualization...")
    visualize_wave_analysis(result, save_path=str(viz_path))
    
    print()
    print("=" * 70)
    print(" Analysis Complete!")
    print("=" * 70)
    print(f"\nGrade: {result['wave_physics']['quality']['grade']}")
    print(f"Quality Score: {result['wave_physics']['quality']['overall_quality']:.2f}/1.00")
    print()


if __name__ == "__main__":
    main()
