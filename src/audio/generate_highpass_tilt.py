"""
Audio Negative Generator — Highpass Spectral Tilt
==============================================
Input/Output Path:
    Input path : datasets/vsc/positive/
    Output path : datasets/vsc/negative/

File name rules:
    f0004_0_sigh.wav  →  f0004_0_sigh_hpf.wav
    (suffix = _hpf)

Script e.g.
    python src/audio/generate_highpass_tilt.py \
      --cutoff-freq 4000.0 \
      --tilt-coeff 0.90 \
      --overwrite
"""

import os
import glob
import argparse
import torch
import torchaudio.functional as F
import soundfile as sf
import numpy as np

def apply_highpass_spectral_tilt_bypass(
    input_dir: str, 
    output_dir: str, 
    cutoff_freq: float = 4000.0, 
    tilt_coeff: float = 0.97,
    overwrite: bool = False
):
    os.makedirs(output_dir, exist_ok=True)
    search_pattern = os.path.join(input_dir, "*.wav")
    wav_files = glob.glob(search_pattern)
    
    if not wav_files:
        print(f"[WARNING] Could not find .wav files in '{input_dir}'.")
        return

    print("[Settings]")
    print(f"  Input dir   : {input_dir}")
    print(f"  Output dir  : {output_dir}")
    print(f"  Cutoff Freq : {cutoff_freq} Hz")
    print(f"  Tilt Coeff  : {tilt_coeff}")
    print(f"  Overwrite   : {overwrite}\n")

    print(f"Converting a total of {len(wav_files)} file(s)... (Soundfile Bypass Mode)\n")

    counts = {"success": 0, "skipped": 0, "failed": 0}

    for file_path in wav_files:
        filename = os.path.basename(file_path)
        
        name, ext = os.path.splitext(filename)
        new_filename = f"{name}_hpf{ext}"
        output_path = os.path.join(output_dir, new_filename)
        
        if os.path.exists(output_path) and not overwrite:
            counts["skipped"] += 1
            continue
        
        try:
            waveform_np, sample_rate = sf.read(file_path)
            
            if waveform_np.ndim == 1:
                waveform_np = waveform_np.reshape(1, -1)
            else:
                waveform_np = waveform_np.T
                
            waveform = torch.from_numpy(waveform_np).float()
            
            filtered_waveform = F.highpass_biquad(waveform, sample_rate, cutoff_freq=cutoff_freq)
            tilted_waveform = F.preemphasis(filtered_waveform, coeff=tilt_coeff)
            
            max_val = torch.max(torch.abs(tilted_waveform))
            if max_val > 0:
                tilted_waveform = tilted_waveform / max_val
                
            out_numpy = tilted_waveform.numpy()
            if out_numpy.shape[0] == 1:
                out_numpy = out_numpy.squeeze(0)
            else:
                out_numpy = out_numpy.T
                
            sf.write(output_path, out_numpy, sample_rate)
            counts["success"] += 1
            
        except Exception as e:
            print(f"[FAILED] Error processing {filename}: {e}")
            counts["failed"] += 1

    print("\n[Complete]")
    print(f"  Success  : {counts['success']}")
    print(f"  Skipped  : {counts['skipped']} (already exists, use --overwrite to replace)")
    print(f"  Failed   : {counts['failed']}")
    print(f"  Saved to : {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audio Negative Generator — Highpass Spectral Tilt",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--input-dir", type=str, 
        default="datasets/vsc/positive/", 
        help="Directory containing original .wav files"
    )
    parser.add_argument(
        "--output-dir", type=str, 
        default="datasets/vsc/negative/", 
        help="Directory to save the negative audio files"
    )
    parser.add_argument(
        "--cutoff-freq", type=float, 
        default=4000.0, 
        help="Cutoff frequency for the highpass filter"
    )
    parser.add_argument(
        "--tilt-coeff", type=float, 
        default=0.97, 
        help="Coefficient for preemphasis (spectral tilt)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", 
        help="Overwrite existing output files"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    apply_highpass_spectral_tilt_bypass(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        cutoff_freq=args.cutoff_freq,
        tilt_coeff=args.tilt_coeff,
        overwrite=args.overwrite
    )