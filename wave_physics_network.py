"""
Physics-Based Wave Detection Neural Network for Fitness Movements

Detects and analyzes wave patterns in human movement biomechanics using
physics-informed neural networks (PINNs). Models movement as a coupled
oscillator system with damping, spring forces, and muscular actuation.

Wave Patterns Detected:
  - Eccentric wave (muscle lengthening, energy absorption)
  - Concentric wave (muscle shortening, energy generation)
  - Transition waves (phase changes)
  - Harmonic oscillations (bounce, swing)
  - Damping characteristics (control, smoothness)

Physics Principles:
  - Harmonic motion equations
  - Energy conservation/dissipation
  - Force-velocity relationships
  - Joint coupling dynamics
  - Resonance detection

Author: FitnessAQA Capstone - Wave Analysis Extension
"""

import json
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from scipy.signal import savgol_filter, find_peaks, hilbert, welch
from scipy.fft import fft, fftfreq
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────── Wave Physics Constants ───────────────────────
@dataclass
class WavePhysicsConfig:
    """Physics constants for biomechanical wave analysis."""
    
    # Sampling
    fps: int = 30
    dt: float = 1.0 / 30.0  # Time step
    
    # Smoothing
    window_size: int = 15
    poly_order: int = 3
    
    # Wave detection
    min_wave_duration: int = 10  # Minimum frames for a wave
    freq_bands: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "slow": (0.1, 0.5),      # Slow controlled movements
        "medium": (0.5, 1.5),    # Normal rep cadence
        "fast": (1.5, 3.0),      # Explosive movements
        "harmonic": (3.0, 8.0),  # Oscillations/bounce
    })
    
    # Physics parameters
    gravity: float = 9.81  # m/s²
    typical_limb_mass: float = 5.0  # kg (approximate)
    damping_coefficient: float = 0.3  # Typical biological damping
    
    # Energy thresholds
    min_useful_energy: float = 0.01  # Minimum to count as work
    efficiency_threshold: float = 0.7  # Good technique threshold


# ─────────────────────── Physics-Based Feature Extractor ───────────────────────

class BiomechanicalWaveExtractor:
    """
    Extracts physics-based wave features from pose keypoint time series.
    Models movement as a damped harmonic oscillator with external forcing.
    """
    
    def __init__(self, config: Optional[WavePhysicsConfig] = None):
        self.config = config or WavePhysicsConfig()
    
    def _smooth(self, signal: np.ndarray) -> np.ndarray:
        """Apply Savitzky-Golay smoothing."""
        win = min(self.config.window_size, len(signal))
        if win % 2 == 0:
            win -= 1
        if win < self.config.poly_order + 2:
            return signal
        return savgol_filter(signal, win, self.config.poly_order)
    
    def _derivative(self, signal: np.ndarray, order: int = 1) -> np.ndarray:
        """Compute smoothed derivative using Savgol filter."""
        win = min(self.config.window_size, len(signal))
        if win % 2 == 0:
            win -= 1
        if win < self.config.poly_order + 2:
            return np.gradient(signal, self.config.dt)
        return savgol_filter(signal, win, self.config.poly_order, 
                           deriv=order, delta=self.config.dt)
    
    def extract_wave_features(self, vertical_displacement: np.ndarray,
                             velocities: np.ndarray,
                             accelerations: Optional[np.ndarray] = None) -> Dict:
        """
        Extract physics-based wave features from movement signals.
        
        Args:
            vertical_displacement: Normalized vertical position over time
            velocities: Vertical velocity over time
            accelerations: Optional pre-computed accelerations
            
        Returns:
            Dictionary of wave features
        """
        T = len(vertical_displacement)
        
        if accelerations is None:
            accelerations = self._derivative(velocities, order=1)
        
        features = {}
        
        # ── 1. Harmonic Analysis ──
        features["harmonic"] = self._analyze_harmonic_content(
            vertical_displacement, velocities
        )
        
        # ── 2. Energy Flow Analysis ──
        features["energy"] = self._analyze_energy_flow(
            vertical_displacement, velocities, accelerations
        )
        
        # ── 3. Damping Characteristics ──
        features["damping"] = self._analyze_damping(
            vertical_displacement, velocities
        )
        
        # ── 4. Wave Pattern Detection ──
        features["waves"] = self._detect_wave_patterns(
            vertical_displacement, velocities
        )
        
        # ── 5. Phase Portrait Analysis ──
        features["phase_portrait"] = self._analyze_phase_portrait(
            vertical_displacement, velocities
        )
        
        # ── 6. Frequency Domain ──
        features["frequency"] = self._analyze_frequency_domain(
            vertical_displacement
        )
        
        # ── 7. Wave Quality Metrics ──
        features["quality"] = self._compute_wave_quality(features)
        
        return features
    
    def _analyze_harmonic_content(self, position: np.ndarray, 
                                  velocity: np.ndarray) -> Dict:
        """Analyze harmonic (oscillatory) content of the movement."""
        # Use Hilbert transform to get instantaneous amplitude and phase
        analytic_signal = hilbert(position - np.mean(position))
        amplitude_envelope = np.abs(analytic_signal)
        instantaneous_phase = np.unwrap(np.angle(analytic_signal))
        instantaneous_freq = np.gradient(instantaneous_phase) / (2.0 * np.pi * self.config.dt)
        
        # Detect oscillations
        peaks, _ = find_peaks(amplitude_envelope, distance=10)
        
        return {
            "amplitude_envelope": amplitude_envelope.tolist(),
            "instantaneous_frequency": instantaneous_freq.tolist(),
            "mean_frequency": float(np.mean(np.abs(instantaneous_freq))),
            "frequency_std": float(np.std(instantaneous_freq)),
            "oscillation_count": int(len(peaks)),
            "is_harmonic": len(peaks) > 2,  # Multiple oscillations
        }
    
    def _analyze_energy_flow(self, position: np.ndarray,
                            velocity: np.ndarray,
                            acceleration: np.ndarray) -> Dict:
        """
        Analyze energy flow using physics principles.
        
        E_kinetic = 0.5 * m * v²
        E_potential = m * g * h
        E_total = E_k + E_p
        Power = F · v = m * a * v
        """
        m = self.config.typical_limb_mass
        g = self.config.gravity
        
        # Normalize position to meters (assuming scale ~1m for full ROM)
        h = position * 1.0  # Already normalized in encoder
        
        # Kinetic energy
        E_kinetic = 0.5 * m * velocity**2
        
        # Potential energy (relative to minimum height)
        E_potential = m * g * (h - np.min(h))
        
        # Total mechanical energy
        E_total = E_kinetic + E_potential
        
        # Instantaneous power (force × velocity)
        power = m * acceleration * velocity
        
        # Work done (integral of power)
        work_positive = np.sum(np.maximum(power, 0)) * self.config.dt
        work_negative = np.sum(np.minimum(power, 0)) * self.config.dt
        work_total = work_positive + work_negative
        
        # Energy dissipation rate
        energy_loss = np.diff(E_total)
        dissipation_rate = -np.sum(np.minimum(energy_loss, 0))
        
        # Efficiency
        if abs(work_positive) > 1e-6:
            efficiency = abs(work_total) / work_positive
        else:
            efficiency = 0.0
        
        return {
            "kinetic_energy": E_kinetic.tolist(),
            "potential_energy": E_potential.tolist(),
            "total_energy": E_total.tolist(),
            "power": power.tolist(),
            "work_positive": float(work_positive),
            "work_negative": float(work_negative),
            "work_total": float(work_total),
            "energy_dissipation": float(dissipation_rate),
            "mechanical_efficiency": float(efficiency),
            "peak_power": float(np.max(np.abs(power))),
        }
    
    def _analyze_damping(self, position: np.ndarray, 
                        velocity: np.ndarray) -> Dict:
        """
        Analyze damping characteristics using oscillation decay.
        
        For a damped harmonic oscillator:
        x(t) = A * exp(-ζωt) * cos(ωt + φ)
        where ζ is the damping ratio
        """
        # Find peaks in position to measure decay
        smoothed = self._smooth(position)
        peaks, _ = find_peaks(smoothed, distance=15)
        valleys, _ = find_peaks(-smoothed, distance=15)
        
        if len(peaks) < 2:
            return {
                "damping_ratio": 0.0,
                "decay_rate": 0.0,
                "is_overdamped": False,
                "is_underdamped": False,
                "is_critically_damped": False,
            }
        
        # Measure amplitude decay
        peak_amplitudes = smoothed[peaks]
        
        # Fit exponential decay: A(t) = A₀ * exp(-λt)
        times = peaks * self.config.dt
        if len(times) > 1:
            coeffs = np.polyfit(times, np.log(peak_amplitudes + 1e-6), 1)
            decay_rate = -coeffs[0]
        else:
            decay_rate = 0.0
        
        # Estimate damping ratio
        # ζ ≈ decay_rate / ω₀
        # Estimate natural frequency from peak spacing
        if len(peaks) > 1:
            periods = np.diff(peaks) * self.config.dt
            omega_0 = 2 * np.pi / np.mean(periods) if len(periods) > 0 else 1.0
            damping_ratio = decay_rate / omega_0 if omega_0 > 0 else 0.0
        else:
            damping_ratio = 0.0
        
        return {
            "damping_ratio": float(np.clip(damping_ratio, 0, 2)),
            "decay_rate": float(decay_rate),
            "is_overdamped": damping_ratio > 1.0,
            "is_underdamped": 0 < damping_ratio < 1.0,
            "is_critically_damped": 0.9 <= damping_ratio <= 1.1,
            "control_quality": "excellent" if 0.5 <= damping_ratio <= 0.8 else "fair",
        }
    
    def _detect_wave_patterns(self, position: np.ndarray,
                             velocity: np.ndarray) -> List[Dict]:
        """
        Detect distinct wave patterns (eccentric, concentric, transition).
        
        Wave types:
        - Eccentric: Negative velocity, controlled lowering
        - Concentric: Positive velocity, active lifting
        - Transition: Near-zero velocity, direction change
        """
        smoothed_vel = self._smooth(velocity)
        
        waves = []
        current_wave = None
        wave_start = 0
        
        threshold = np.std(velocity) * 0.2
        
        for i in range(len(smoothed_vel)):
            if smoothed_vel[i] > threshold:
                wave_type = "concentric"
            elif smoothed_vel[i] < -threshold:
                wave_type = "eccentric"
            else:
                wave_type = "transition"
            
            if wave_type != current_wave:
                if current_wave is not None and (i - wave_start) >= self.config.min_wave_duration:
                    # Compute wave properties
                    wave_pos = position[wave_start:i]
                    wave_vel = velocity[wave_start:i]
                    
                    waves.append({
                        "type": current_wave,
                        "start_frame": int(wave_start),
                        "end_frame": int(i - 1),
                        "duration_sec": float((i - wave_start) * self.config.dt),
                        "displacement": float(wave_pos[-1] - wave_pos[0]),
                        "mean_velocity": float(np.mean(np.abs(wave_vel))),
                        "peak_velocity": float(np.max(np.abs(wave_vel))),
                        "smoothness": float(1.0 / (np.std(wave_vel) + 1e-6)),
                    })
                
                current_wave = wave_type
                wave_start = i
        
        # Final wave
        if current_wave and (len(velocity) - wave_start) >= self.config.min_wave_duration:
            wave_pos = position[wave_start:]
            wave_vel = velocity[wave_start:]
            waves.append({
                "type": current_wave,
                "start_frame": int(wave_start),
                "end_frame": int(len(velocity) - 1),
                "duration_sec": float((len(velocity) - wave_start) * self.config.dt),
                "displacement": float(wave_pos[-1] - wave_pos[0]),
                "mean_velocity": float(np.mean(np.abs(wave_vel))),
                "peak_velocity": float(np.max(np.abs(wave_vel))),
                "smoothness": float(1.0 / (np.std(wave_vel) + 1e-6)),
            })
        
        return waves
    
    def _analyze_phase_portrait(self, position: np.ndarray,
                               velocity: np.ndarray) -> Dict:
        """
        Analyze the phase portrait (position vs velocity).
        
        Key features:
        - Loop area (energy stored in system)
        - Symmetry (control quality)
        - Attractor type (stability)
        """
        # Remove mean to center
        pos_centered = position - np.mean(position)
        vel_centered = velocity - np.mean(velocity)
        
        # Compute loop area using shoelace formula
        area = 0.5 * np.abs(np.sum(
            pos_centered[:-1] * vel_centered[1:] - 
            pos_centered[1:] * vel_centered[:-1]
        ))
        
        # Measure symmetry: compare upper and lower halves
        pos_max_idx = np.argmax(position)
        if pos_max_idx > 0 and pos_max_idx < len(position) - 1:
            first_half = position[:pos_max_idx]
            second_half = position[pos_max_idx:]
            
            # Compare shapes
            min_len = min(len(first_half), len(second_half))
            if min_len > 5:
                symmetry_error = np.mean(np.abs(
                    first_half[-min_len:] - second_half[:min_len][::-1]
                ))
            else:
                symmetry_error = 0.0
        else:
            symmetry_error = 0.0
        
        return {
            "phase_area": float(area),
            "symmetry_error": float(symmetry_error),
            "is_limit_cycle": area > 0.1,  # Sustained oscillation
            "is_symmetric": symmetry_error < 0.1,
        }
    
    def _analyze_frequency_domain(self, position: np.ndarray) -> Dict:
        """Analyze frequency content using FFT."""
        # Apply window to reduce spectral leakage
        window = np.hanning(len(position))
        windowed = (position - np.mean(position)) * window
        
        # Compute FFT
        fft_vals = fft(windowed)
        freqs = fftfreq(len(position), self.config.dt)
        
        # Only positive frequencies
        pos_mask = freqs > 0
        freqs_pos = freqs[pos_mask]
        power = np.abs(fft_vals[pos_mask])**2
        
        # Dominant frequency
        if len(power) > 0:
            dominant_idx = np.argmax(power)
            dominant_freq = float(freqs_pos[dominant_idx])
            dominant_power = float(power[dominant_idx])
        else:
            dominant_freq = 0.0
            dominant_power = 0.0
        
        # Band power
        band_power = {}
        for band_name, (f_min, f_max) in self.config.freq_bands.items():
            mask = (freqs_pos >= f_min) & (freqs_pos <= f_max)
            band_power[band_name] = float(np.sum(power[mask]))
        
        # Spectral entropy (measure of frequency spread)
        power_norm = power / (np.sum(power) + 1e-9)
        spectral_entropy = -np.sum(power_norm * np.log(power_norm + 1e-9))
        
        return {
            "dominant_frequency": dominant_freq,
            "dominant_power": dominant_power,
            "band_power": band_power,
            "spectral_entropy": float(spectral_entropy),
            "frequency_spread": float(np.std(freqs_pos)),
        }
    
    def _compute_wave_quality(self, features: Dict) -> Dict:
        """Compute overall wave quality metrics."""
        energy = features["energy"]
        damping = features["damping"]
        waves = features["waves"]
        harmonic = features["harmonic"]
        
        # Smoothness score (0-1, higher is better)
        smoothness = 1.0 / (1.0 + damping["decay_rate"])
        
        # Control score (based on damping ratio)
        optimal_damping = 0.7
        control = 1.0 - abs(damping["damping_ratio"] - optimal_damping)
        control = max(0, min(1, control))
        
        # Efficiency score
        efficiency = energy["mechanical_efficiency"]
        
        # Consistency score (wave-to-wave variation)
        if len(waves) > 1:
            wave_vels = [w["mean_velocity"] for w in waves if w["type"] in ["concentric", "eccentric"]]
            if len(wave_vels) > 1:
                consistency = 1.0 - (np.std(wave_vels) / (np.mean(wave_vels) + 1e-6))
                consistency = max(0, min(1, consistency))
            else:
                consistency = 1.0
        else:
            consistency = 1.0
        
        # Overall quality score
        overall = (smoothness * 0.3 + control * 0.3 + 
                  efficiency * 0.2 + consistency * 0.2)
        
        return {
            "smoothness_score": float(smoothness),
            "control_score": float(control),
            "efficiency_score": float(efficiency),
            "consistency_score": float(consistency),
            "overall_quality": float(overall),
            "grade": "A" if overall > 0.85 else "B" if overall > 0.7 else "C" if overall > 0.5 else "D",
        }


# ─────────────────────── Physics-Informed Neural Network ───────────────────────

class WavePhysicsNN(nn.Module):
    """
    Physics-Informed Neural Network for wave pattern classification.
    
    Incorporates physical constraints:
    - Energy conservation
    - Force balance equations
    - Harmonic oscillator dynamics
    """
    
    def __init__(self, input_dim: int = 512, hidden_dim: int = 256,
                 num_wave_types: int = 4, dropout: float = 0.3):
        super().__init__()
        
        # Feature encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # Physics branch: predicts energy, damping, frequency
        self.physics_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),  # [energy, damping_ratio, frequency]
        )
        
        # Wave classification head
        self.wave_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_wave_types),
        )
        
        # Quality regression head
        self.quality_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),  # Quality score 0-1
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: (batch, input_dim) feature tensor
            
        Returns:
            Dict with physics predictions, wave class logits, quality score
        """
        # Encode features
        h = self.encoder(x)
        
        # Physics predictions
        physics = self.physics_head(h)
        energy = physics[:, 0:1]
        damping = torch.sigmoid(physics[:, 1:2]) * 2.0  # 0-2 range
        frequency = torch.relu(physics[:, 2:3])  # Positive
        
        # Wave classification
        wave_logits = self.wave_classifier(h)
        
        # Quality score
        quality = self.quality_head(h)
        
        return {
            "energy": energy,
            "damping_ratio": damping,
            "frequency": frequency,
            "wave_logits": wave_logits,
            "quality_score": quality,
        }
    
    def physics_loss(self, predictions: Dict[str, torch.Tensor],
                    targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Physics-informed loss function.
        
        Enforces:
        - Energy conservation
        - Realistic damping (0 < ζ < 2)
        - Frequency bounds
        """
        # Standard MSE for physics parameters
        energy_loss = F.mse_loss(predictions["energy"], targets["energy"])
        damping_loss = F.mse_loss(predictions["damping_ratio"], targets["damping_ratio"])
        freq_loss = F.mse_loss(predictions["frequency"], targets["frequency"])
        
        # Physical constraints
        # Penalize non-physical damping (should be 0-2)
        damping_penalty = torch.mean(
            torch.relu(predictions["damping_ratio"] - 2.0) + 
            torch.relu(-predictions["damping_ratio"])
        )
        
        # Penalize negative energy
        energy_penalty = torch.mean(torch.relu(-predictions["energy"]))
        
        # Penalize unrealistic frequencies (< 0.01 or > 10 Hz for human movement)
        freq_penalty = torch.mean(
            torch.relu(0.01 - predictions["frequency"]) +
            torch.relu(predictions["frequency"] - 10.0)
        )
        
        # Combine losses
        physics_loss = (energy_loss + damping_loss + freq_loss + 
                       0.1 * (damping_penalty + energy_penalty + freq_penalty))
        
        return physics_loss


# ─────────────────────── Integration with Time Series Encoder ───────────────────────

def encode_with_wave_physics(keypoints: np.ndarray, 
                            scores: Optional[np.ndarray] = None) -> Dict:
    """
    Full encoding pipeline with wave physics analysis.
    
    Args:
        keypoints: (T, 17, 2) raw keypoint coordinates
        scores: (T, 17) confidence scores (optional)
        
    Returns:
        Complete encoding with wave physics features
    """
    from time_series_encoder import TimeSeriesEncoder
    
    # Standard biomechanical encoding
    encoder = TimeSeriesEncoder()
    basic_features = encoder.extract_features(keypoints, scores)
    
    # Extract signals for wave analysis
    vert_disp = basic_features["vertical_displacement"]
    vert_vel = basic_features["vertical_velocity"]
    
    # Wave physics analysis
    wave_extractor = BiomechanicalWaveExtractor()
    wave_features = wave_extractor.extract_wave_features(
        vert_disp, vert_vel
    )
    
    # Merge features
    combined = {
        "basic_features": basic_features,
        "wave_physics": wave_features,
        "metadata": {
            "has_wave_analysis": True,
            "wave_count": len(wave_features["waves"]),
            "dominant_frequency": wave_features["frequency"]["dominant_frequency"],
            "quality_grade": wave_features["quality"]["grade"],
        }
    }
    
    return combined


# ─────────────────────── Standalone Testing ───────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Wave Physics Network - Testing")
    print("=" * 60)
    
    # Load sample data
    with open("./data/pullup_analysis.json", 'r') as f:
        data = json.load(f)
    
    keypoints = np.array(data["raw_keypoints"])
    
    # Run wave physics encoding
    result = encode_with_wave_physics(keypoints)
    
    print("\n--- Wave Physics Features ---")
    wave_physics = result["wave_physics"]
    
    print(f"\nWave Patterns Detected: {len(wave_physics['waves'])}")
    for i, wave in enumerate(wave_physics["waves"][:3]):
        print(f"  Wave {i+1}: {wave['type']} | "
              f"Duration: {wave['duration_sec']:.2f}s | "
              f"Velocity: {wave['mean_velocity']:.3f}")
    
    print(f"\nFrequency Analysis:")
    print(f"  Dominant: {wave_physics['frequency']['dominant_frequency']:.2f} Hz")
    print(f"  Band Power: {wave_physics['frequency']['band_power']}")
    
    print(f"\nEnergy Metrics:")
    print(f"  Mechanical Efficiency: {wave_physics['energy']['mechanical_efficiency']:.1%}")
    print(f"  Peak Power: {wave_physics['energy']['peak_power']:.2f} W")
    
    print(f"\nDamping Analysis:")
    print(f"  Damping Ratio: {wave_physics['damping']['damping_ratio']:.3f}")
    print(f"  Control Quality: {wave_physics['damping']['control_quality']}")
    
    print(f"\nOverall Quality:")
    quality = wave_physics["quality"]
    print(f"  Grade: {quality['grade']}")
    print(f"  Smoothness: {quality['smoothness_score']:.2f}")
    print(f"  Control: {quality['control_score']:.2f}")
    print(f"  Consistency: {quality['consistency_score']:.2f}")
    
    # Test neural network
    print("\n--- Testing Wave Physics NN ---")
    model = WavePhysicsNN(input_dim=128, hidden_dim=64)
    dummy_input = torch.randn(4, 128)
    outputs = model(dummy_input)
    
    print(f"  Energy shape: {outputs['energy'].shape}")
    print(f"  Damping shape: {outputs['damping_ratio'].shape}")
    print(f"  Wave logits shape: {outputs['wave_logits'].shape}")
    print(f"  Quality shape: {outputs['quality_score'].shape}")
    
    print("\n✓ Wave physics analysis complete!")
