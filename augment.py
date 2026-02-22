import os
import glob
import librosa
import soundfile as sf
import numpy as np
import warnings

# Ignore librosa warnings
warnings.filterwarnings('ignore')

def add_noise(data, noise_factor=0.005):
    noise = np.random.randn(len(data))
    return data + noise_factor * noise

def shift_pitch(data, sr, n_steps):
    return librosa.effects.pitch_shift(y=data, sr=sr, n_steps=n_steps)

base_dir = "voice_data"
classes = ['pi_on', 'pi_off', 'background']

print("Starting artificial data augmentation...")
total_augmented = 0

for c in classes:
    class_dir = os.path.join(base_dir, c)
    # Only load original files to prevent runaway augmentation
    files = [f for f in glob.glob(os.path.join(class_dir, "*.wav")) if "aug_" not in f]
    
    for f in files:
        audio, sr = librosa.load(f, sr=16000)
        base_name = f.replace(".wav", "")
        
        try:
            # 1. Add Background Static/Noise
            n_audio = add_noise(audio, noise_factor=0.01)
            sf.write(f"{base_name}_aug_noise.wav", n_audio, sr)
            
            # 2. Shift Pitch UP (Simulates higher-pitched voice)
            p_up = shift_pitch(audio, sr, n_steps=2.0)
            sf.write(f"{base_name}_aug_pitchUP.wav", p_up, sr)
            
            # 3. Shift Pitch DOWN (Simulates lower-pitched voice)
            p_down = shift_pitch(audio, sr, n_steps=-2.0)
            sf.write(f"{base_name}_aug_pitchDN.wav", p_down, sr)
            
            total_augmented += 3
        except Exception as e:
            print(f"Skipping {f} due to error: {e}")

print(f"Successfully generated {total_augmented} artificial training files!")
