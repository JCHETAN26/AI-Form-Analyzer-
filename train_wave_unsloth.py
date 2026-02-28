"""
Unsloth Fine-Tuning Script with Wave Physics Integration

Trains FitnessGPT to understand biomechanical wave patterns using
physics-informed features. The LLM learns to interpret wave characteristics
and provide expert coaching based on movement physics.

Key Enhancements:
  - Wave pattern encoding in training data
  - Physics-based quality assessment
  - Energy flow and damping analysis
  - Harmonic oscillation detection
  - Frequency domain features

Usage:
    python train_wave_unsloth.py --data ./outputs/train_wave_alpaca.json
    python train_wave_unsloth.py --build_dataset  # Generate wave-enhanced dataset first

Author: FitnessAQA Capstone - Wave Integration
"""

import argparse
import json
import os
import numpy as np

# Limit to 1 GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import sys
import torch
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune LLM with wave physics understanding"
    )
    
    # Data
    parser.add_argument("--data", type=str, 
                       default="./outputs/train_wave_alpaca.json",
                       help="Path to wave-enhanced training data JSON")
    parser.add_argument("--build_dataset", action="store_true",
                       help="Build wave-enhanced dataset from raw data")
    parser.add_argument("--raw_data_dir", type=str, 
                       default="./data",
                       help="Directory with raw pullup_analysis.json files")
    parser.add_argument("--format", type=str, default="alpaca",
                       choices=["alpaca", "sharegpt"],
                       help="Dataset format")
    parser.add_argument("--val_split", type=float, default=0.1,
                       help="Validation split ratio")
    
    # Model
    parser.add_argument("--model", type=str,
                       default="unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
                       help="Base model from Unsloth hub")
    parser.add_argument("--max_seq_length", type=int, default=4096,
                       help="Maximum sequence length")
    parser.add_argument("--load_in_4bit", action="store_true", default=True,
                       help="Load model in 4-bit quantization")
    
    # LoRA
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    
    # Training
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    
    # Output
    parser.add_argument("--output_dir", type=str,
                       default="./outputs/fitness_wave_gpt")
    parser.add_argument("--save_method", type=str, default="lora",
                       choices=["lora", "merged_16bit", "merged_4bit", "gguf"])
    parser.add_argument("--push_to_hub", action="store_true", default=False)
    parser.add_argument("--hub_model_id", type=str, default=None)
    
    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--dry_run", action="store_true", default=False)
    
    return parser.parse_args()


# ───────────────── Wave-Enhanced Dataset Builder ─────────────────

def build_wave_dataset(raw_data_dir: str, output_path: str):
    """
    Build training dataset with wave physics features.
    
    Generates instruction-tuning examples that teach the LLM to:
    - Recognize wave patterns in movement
    - Assess wave quality
    - Provide physics-based coaching
    """
    print("\n[Dataset Builder] Generating wave-enhanced training data...")
    
    from wave_physics_network import encode_with_wave_physics
    
    # Find all analysis files
    data_dir = Path(raw_data_dir)
    json_files = list(data_dir.glob("**/pullup_analysis.json"))
    
    if len(json_files) == 0:
        print(f"  No pullup_analysis.json files found in {raw_data_dir}")
        print(f"  Please run the pose estimation pipeline first.")
        sys.exit(1)
    
    print(f"  Found {len(json_files)} data files")
    
    training_examples = []
    
    for json_path in json_files:
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            keypoints = np.array(data["raw_keypoints"])
            video_id = data.get("video_id", json_path.stem)
            
            # Extract wave physics features
            result = encode_with_wave_physics(keypoints)
            wave_physics = result["wave_physics"]
            basic_features = result["basic_features"]
            
            # Generate diverse training examples
            examples = _generate_training_examples(
                video_id, wave_physics, basic_features
            )
            training_examples.extend(examples)
            
        except Exception as e:
            print(f"  Warning: Failed to process {json_path}: {e}")
            continue
    
    print(f"  Generated {len(training_examples)} training examples")
    
    # Save to JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(training_examples, f, indent=2)
    
    print(f"  Saved to {output_path}")
    return training_examples


def _generate_training_examples(video_id: str, wave_physics: dict,
                                basic_features: dict) -> list:
    """Generate diverse instruction-tuning examples from wave data."""
    
    examples = []
    
    # ── Example 1: Wave Pattern Description ──
    waves = wave_physics["waves"]
    wave_summary = []
    for w in waves[:5]:
        wave_summary.append(
            f"{w['type']} wave ({w['duration_sec']:.1f}s, "
            f"v={w['mean_velocity']:.2f}, smoothness={w['smoothness']:.2f})"
        )
    
    examples.append({
        "instruction": "Describe the wave patterns detected in this movement.",
        "input": f"Video: {video_id}\nWave count: {len(waves)}",
        "output": (
            f"I detected {len(waves)} distinct wave patterns:\n" +
            "\n".join(f"- {ws}" for ws in wave_summary[:3]) +
            f"\n\nThe movement shows {wave_physics['harmonic']['oscillation_count']} "
            f"oscillations with a dominant frequency of "
            f"{wave_physics['frequency']['dominant_frequency']:.2f} Hz."
        ),
        "system": "You are a biomechanics expert analyzing exercise technique through wave physics."
    })
    
    # ── Example 2: Energy Analysis ──
    energy = wave_physics["energy"]
    examples.append({
        "instruction": "Analyze the energy efficiency of this movement.",
        "input": (
            f"Video: {video_id}\n"
            f"Work positive: {energy['work_positive']:.2f} J\n"
            f"Work negative: {energy['work_negative']:.2f} J\n"
            f"Mechanical efficiency: {energy['mechanical_efficiency']:.1%}"
        ),
        "output": (
            f"The mechanical efficiency is {energy['mechanical_efficiency']:.1%}, "
            f"{'which is excellent' if energy['mechanical_efficiency'] > 0.8 else 'which needs improvement'}. "
            f"The athlete generated {energy['work_positive']:.2f} J of positive work "
            f"during the concentric phase and absorbed {abs(energy['work_negative']):.2f} J "
            f"during the eccentric phase. "
            f"Peak power output was {energy['peak_power']:.1f} W. "
            f"{'This indicates strong explosive strength.' if energy['peak_power'] > 50 else 'Consider power training to increase explosiveness.'}"
        ),
        "system": "You are a strength coach analyzing movement energetics."
    })
    
    # ── Example 3: Damping and Control ──
    damping = wave_physics["damping"]
    quality = wave_physics["quality"]
    
    examples.append({
        "instruction": "Assess the movement control and damping characteristics.",
        "input": (
            f"Video: {video_id}\n"
            f"Damping ratio: {damping['damping_ratio']:.3f}\n"
            f"Control score: {quality['control_score']:.2f}\n"
            f"Quality grade: {quality['grade']}"
        ),
        "output": (
            f"The damping ratio is {damping['damping_ratio']:.3f}, indicating "
            f"{'excellent control - movements are smooth and well-regulated' if damping['is_critically_damped'] else ''}"
            f"{'good control with slight oscillation' if damping['is_underdamped'] and not damping['is_critically_damped'] else ''}"
            f"{'excessive damping - movements may be too slow or restricted' if damping['is_overdamped'] else ''}. "
            f"Overall quality grade: {quality['grade']}. "
            f"Control score: {quality['control_score']:.2f}/1.00. "
            f"{'The athlete demonstrates expert-level movement control.' if quality['control_score'] > 0.85 else 'There is room for improvement in movement control and smoothness.'}"
        ),
        "system": "You are a biomechanics coach specializing in movement quality."
    })
    
    # ── Example 4: Frequency Domain Analysis ──
    freq = wave_physics["frequency"]
    band_power = freq["band_power"]
    
    dominant_band = max(band_power.items(), key=lambda x: x[1])[0]
    
    examples.append({
        "instruction": "What does the frequency analysis reveal about movement tempo?",
        "input": (
            f"Video: {video_id}\n"
            f"Dominant frequency: {freq['dominant_frequency']:.2f} Hz\n"
            f"Band powers: {band_power}"
        ),
        "output": (
            f"The dominant frequency is {freq['dominant_frequency']:.2f} Hz, "
            f"which falls in the '{dominant_band}' tempo range. "
            f"Most power is concentrated in the {dominant_band} frequency band "
            f"({band_power[dominant_band]:.1f} units). "
            f"This suggests {'controlled, deliberate movements' if dominant_band in ['slow', 'medium'] else 'explosive, rapid movements'}. "
            f"{'The athlete should focus on tempo control.' if dominant_band == 'fast' else 'Good tempo control.'}"
        ),
        "system": "You are analyzing movement tempo and rhythm."
    })
    
    # ── Example 5: Comprehensive Form Assessment ──
    examples.append({
        "instruction": "Provide a comprehensive form assessment based on wave physics.",
        "input": f"Video: {video_id}\nAnalyze the technique quality.",
        "output": (
            f"**Movement Quality Assessment - Grade: {quality['grade']}**\n\n"
            f"**Smoothness:** {quality['smoothness_score']:.2f}/1.00 - "
            f"{'Excellent fluid motion' if quality['smoothness_score'] > 0.8 else 'Some jerky movements detected'}\n\n"
            f"**Control:** {quality['control_score']:.2f}/1.00 - "
            f"Damping ratio of {damping['damping_ratio']:.3f} indicates {damping['control_quality']} control\n\n"
            f"**Efficiency:** {quality['efficiency_score']:.2f}/1.00 - "
            f"Mechanical efficiency of {energy['mechanical_efficiency']:.1%}\n\n"
            f"**Consistency:** {quality['consistency_score']:.2f}/1.00 - "
            f"{'Very consistent between reps' if quality['consistency_score'] > 0.85 else 'Some variation between reps'}\n\n"
            f"**Wave Patterns:** {len(waves)} distinct phases detected\n"
            f"**Dominant Frequency:** {freq['dominant_frequency']:.2f} Hz ({dominant_band} tempo)\n\n"
            f"**Recommendations:**\n"
            f"{'- Maintain this excellent form!' if quality['overall_quality'] > 0.85 else ''}"
            f"{'- Focus on smoother transitions between phases' if quality['smoothness_score'] < 0.7 else ''}"
            f"{'- Work on eccentric control to improve efficiency' if energy['mechanical_efficiency'] < 0.7 else ''}"
            f"{'- Practice maintaining consistent tempo across reps' if quality['consistency_score'] < 0.7 else ''}"
        ),
        "system": "You are an expert movement coach providing detailed biomechanical feedback."
    })
    
    # ── Example 6: Coaching Cue Generation ──
    if quality['overall_quality'] < 0.7:
        main_issue = min([
            ("smoothness", quality['smoothness_score']),
            ("control", quality['control_score']),
            ("efficiency", quality['efficiency_score']),
        ], key=lambda x: x[1])[0]
        
        examples.append({
            "instruction": "Generate coaching cues to improve this movement.",
            "input": f"Video: {video_id}\nMain weakness: {main_issue}",
            "output": _generate_coaching_cues(main_issue, wave_physics, basic_features),
            "system": "You are a strength coach providing actionable feedback."
        })
    
    return examples


def _generate_coaching_cues(weakness: str, wave_physics: dict, 
                           basic_features: dict) -> str:
    """Generate specific coaching cues based on detected weakness."""
    
    cues = {
        "smoothness": (
            "To improve movement smoothness:\n"
            "1. Slow down your tempo - focus on deliberate, controlled motion\n"
            "2. Eliminate 'jerky' transitions between eccentric and concentric phases\n"
            "3. Breathe rhythmically - exhale on exertion, inhale on descent\n"
            "4. Visualize moving through honey - maintain constant tension\n"
            "5. Film yourself and watch for sudden speed changes"
        ),
        "control": (
            "To improve movement control:\n"
            "1. Add pause holds at peak positions (2-3 seconds)\n"
            "2. Practice eccentric-only reps with 5-second lowering phases\n"
            "3. Reduce weight/assistance to perfect the pattern\n"
            "4. Focus on maintaining rigid core throughout\n"
            "5. Think 'tension before motion' - engage muscles before moving"
        ),
        "efficiency": (
            "To improve mechanical efficiency:\n"
            "1. Minimize horizontal body swing - stay vertical\n"
            "2. Engage lats earlier in the pull - think 'elbows to hips'\n"
            "3. Reduce momentum - use muscle force, not bounce\n"
            "4. Keep shoulders packed down and back\n"
            "5. Practice dead-hang starts to eliminate kipping"
        ),
    }
    
    return cues.get(weakness, "Focus on overall movement quality and consistency.")


# ───────────────── Alpaca Prompt Template ─────────────────

ALPACA_TEMPLATE = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### System:
{system}

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

ALPACA_TEMPLATE_NO_INPUT = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### System:
{system}

### Instruction:
{instruction}

### Response:
{output}"""


def formatting_prompts_func(examples):
    """Format examples into Alpaca-style prompts for training."""
    instructions = examples["instruction"]
    inputs = examples.get("input", [""] * len(instructions))
    outputs = examples["output"]
    systems = examples.get("system", [""] * len(instructions))
    
    texts = []
    for instruction, inp, output, system in zip(instructions, inputs, outputs, systems):
        if inp and inp.strip():
            text = ALPACA_TEMPLATE.format(
                system=system, instruction=instruction,
                input=inp, output=output
            )
        else:
            text = ALPACA_TEMPLATE_NO_INPUT.format(
                system=system, instruction=instruction, output=output
            )
        texts.append(text)
    
    return {"text": texts}


# ───────────────── Main Training Loop ─────────────────

def main():
    args = parse_args()
    
    print("=" * 60)
    print("  FitnessGPT — Wave Physics Training Pipeline")
    print("=" * 60)
    
    # ─────────── Dataset Building ───────────
    if args.build_dataset:
        print("\n[Building Wave-Enhanced Dataset]")
        build_wave_dataset(args.raw_data_dir, args.data)
        print("\n✓ Dataset build complete!")
        if args.dry_run:
            return
    
    # ─────────── Step 1: Load Dataset ───────────
    print(f"\n[1/5] Loading dataset from {args.data}...")
    
    if not os.path.exists(args.data):
        print(f"  Dataset not found at {args.data}")
        print(f"  Run with --build_dataset flag first to generate training data.")
        sys.exit(1)
    
    with open(args.data, 'r') as f:
        raw_data = json.load(f)
    
    print(f"  Loaded {len(raw_data)} wave-enhanced examples")
    
    if args.dry_run:
        print("\n  [DRY RUN] Dataset loaded successfully. Exiting.")
        print(f"  Sample instruction: {raw_data[0]['instruction']}")
        print(f"  Sample output preview: {raw_data[0]['output'][:150]}...")
        return
    
    # ─────────── Step 2: Load Model ───────────
    print(f"\n[2/5] Loading model: {args.model}")
    
    from unsloth import FastLanguageModel
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        dtype=torch.float16,
    )
    
    print(f"  Model loaded: {model.config._name_or_path}")
    print(f"  Parameters: {model.num_parameters():,}")
    
    # ─────────── Step 3: Apply LoRA ───────────
    print(f"\n[3/5] Applying LoRA (r={args.lora_r}, alpha={args.lora_alpha})...")
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        use_gradient_checkpointing=True,
        random_state=args.seed,
    )
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")
    
    # ─────────── Step 4: Prepare Data ───────────
    print(f"\n[4/5] Preparing training data ({args.format} format)...")
    
    from datasets import Dataset
    
    if args.format == "sharegpt":
        from unsloth.chat_templates import get_chat_template
        tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")
        
        from unsloth.chat_templates import standardize_sharegpt
        dataset = standardize_sharegpt(Dataset.from_list(raw_data))
        
        def sharegpt_format(examples):
            convos = examples["conversations"]
            texts = [
                tokenizer.apply_chat_template(
                    convo, tokenize=False, add_generation_prompt=False
                )
                for convo in convos
            ]
            return {"text": texts}
        
        dataset = dataset.map(sharegpt_format, batched=True)
    else:
        # Alpaca format
        dataset = Dataset.from_list(raw_data)
        dataset = dataset.map(formatting_prompts_func, batched=True)
    
    # Train/val split
    if args.val_split > 0:
        split = dataset.train_test_split(test_size=args.val_split, seed=args.seed)
        train_dataset = split["train"]
        eval_dataset = split["test"]
        print(f"  Train: {len(train_dataset)}, Val: {len(eval_dataset)}")
    else:
        train_dataset = dataset
        eval_dataset = None
        print(f"  Train: {len(train_dataset)} (no validation split)")
    
    # ─────────── Step 5: Train ───────────
    print(f"\n[5/5] Training for {args.epochs} epochs...")
    
    from trl import SFTTrainer
    from transformers import TrainingArguments
    
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        
        logging_steps=args.logging_steps,
        logging_dir=os.path.join(args.output_dir, "logs"),
        report_to="none",
        
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=args.save_steps if eval_dataset else None,
        
        fp16=True,
        bf16=False,
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        
        seed=args.seed,
    )
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=True,
        args=training_args,
    )
    
    # Memory stats
    if torch.cuda.is_available():
        gpu_stats = torch.cuda.get_device_properties(0)
        reserved = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
        print(f"  GPU: {gpu_stats.name} ({gpu_stats.total_memory / 1024**3:.1f} GB)")
        print(f"  Reserved VRAM: {reserved} GB")
    
    # Train
    trainer_stats = trainer.train()
    
    print(f"\n  Training complete!")
    print(f"  Loss: {trainer_stats.training_loss:.4f}")
    print(f"  Runtime: {trainer_stats.metrics['train_runtime']:.0f}s")
    if torch.cuda.is_available():
        peak_mem = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
        print(f"  Peak VRAM: {peak_mem} GB")
    
    # ─────────── Save Model ───────────
    print(f"\n  Saving model ({args.save_method})...")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.save_method == "lora":
        model.save_pretrained(os.path.join(args.output_dir, "lora_adapter"))
        tokenizer.save_pretrained(os.path.join(args.output_dir, "lora_adapter"))
        print(f"  LoRA adapter saved to {args.output_dir}/lora_adapter")
        
    elif args.save_method == "merged_16bit":
        model.save_pretrained_merged(
            os.path.join(args.output_dir, "merged_16bit"),
            tokenizer, save_method="merged_16bit"
        )
        print(f"  Merged 16-bit model saved.")
        
    elif args.save_method == "merged_4bit":
        model.save_pretrained_merged(
            os.path.join(args.output_dir, "merged_4bit"),
            tokenizer, save_method="merged_4bit_forced"
        )
        print(f"  Merged 4-bit model saved.")
        
    elif args.save_method == "gguf":
        model.save_pretrained_gguf(
            os.path.join(args.output_dir, "gguf"),
            tokenizer,
            quantization_method="q4_k_m",
        )
        print(f"  GGUF model saved (q4_k_m quantization).")
    
    if args.push_to_hub and args.hub_model_id:
        print(f"\n  Pushing to HF Hub: {args.hub_model_id}")
        model.push_to_hub(args.hub_model_id, tokenizer=tokenizer)
        print(f"  Push complete.")
    
    print("\n" + "=" * 60)
    print("  Wave Physics Training Complete!")
    print(f"  Model saved to: {args.output_dir}")
    print(f"  The LLM now understands biomechanical wave patterns!")
    print("=" * 60)


if __name__ == "__main__":
    main()
