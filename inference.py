"""
ExecuTorch-based Inference Script for Raspberry Pi.
"""
import numpy as np
import torch
import time
import sys
import os
import argparse
from typing import Optional
from collections import deque
from scipy import signal
import librosa

# Try to import executorch (must be installed on Pi)
try:
    from executorch.runtime import Runtime
except ImportError:
    print("executorch module not found.")
    sys.exit(1)

# Import hardware drivers
try:
    from led_control import LEDController
    from usb_microphone_driver import USBMicrophoneDriver
except ImportError:
    print("Hardware drivers not found. Running in simulation mode (no LED/Mic).")
    LEDController = None
    USBMicrophoneDriver = None

# =================================================================
# PREPROCESSOR
# =================================================================
class VoicePreprocessor:
    def __init__(self, sample_rate: int = 16000, n_mfcc: int = 20):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc

    def normalize(self, audio: np.ndarray) -> np.ndarray:
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio

    # NOTE: trim_silence removed from default pipeline to ensure fixed input size!
    def trim_silence(self, audio: np.ndarray, top_db: int = 20) -> np.ndarray:
        trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
        return trimmed

    def butter_bandpass(self, audio, fs, order=5, lowcut=80, highcut=8000):
        nyq = 0.5 * fs
        if highcut >= nyq:
            highcut = nyq - 1  # Fix for filter stability
            
        low = lowcut / nyq
        high = highcut / nyq
        b, a = signal.butter(order, [low, high], btype='band')
        y = signal.lfilter(b, a, audio)
        return y

    def preprocess(self, audio: np.ndarray) -> np.ndarray:
        # Match training exactly: ONLY bandpass filtering. 
        # Do NOT normalize or trim silence here to prevent extreme volume distortion on Pi.
        audio = self.butter_bandpass(audio, self.sample_rate)
        return audio

    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=400,
            hop_length=160
        )
        return mfccs

# =================================================================
# MAIN INFERENCE LOGIC
# =================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='keyword_model.pte', help='Path to .pte model')
    args = parser.parse_args()

    # Initialize Hardware
    mic = USBMicrophoneDriver() if USBMicrophoneDriver else None
    led = LEDController() if LEDController else None
    
    # Initialize Model
    print(f"Loading ExecuTorch model: {args.model}...")
    try:
        runtime = Runtime.get()
        program = runtime.load_program(args.model)
        method_name = "forward"
        print(f"  -> Loading method: {method_name}")
        model_method = program.load_method(method_name)
    except Exception as e:
        print(f"Failed to load ExecuTorch model: {e}")
        return

    # Initialize Preprocessor
    preprocessor = VoicePreprocessor()
    
    print("Listening...")
    print("'Pi On' -> LED ON | 'Pi Off' -> LED OFF")
    
    # ---- Anti-False-Positive Systems ----
    # 1) Voice Activity Detection: Only run the model if audio energy suggests speech
    #    Background hum is typically low-energy; speech has sharp energy spikes.
    SPEECH_ENERGY_THRESHOLD = 0.03  # Low threshold - just filter dead silence
    
    # 2) Consecutive Vote: Require the SAME command predicted N times in a row
    REQUIRED_VOTES = 1  # Back to instant trigger - model is accurate enough now
    vote_history = []  # Track last N predictions
    
    print("Listening...")
    print("'Pi On' -> LED ON | 'Pi Off' -> LED OFF")
    print(f"[Anti-FP] Speech energy threshold: {SPEECH_ENERGY_THRESHOLD}")
    print(f"[Anti-FP] Required consecutive votes: {REQUIRED_VOTES}")
    
    try:
        while True:
            if mic:
                print("Listening...", end='\r')
                audio = mic.record_seconds(2.0)
            else:
                print("Using simulated audio...")
                time.sleep(2)
                audio = np.random.uniform(-0.1, 0.1, 32000).astype(np.float32)

            # ---- GATE 1: Dead Silence Check ----
            max_amp = np.max(np.abs(audio))
            if max_amp < 0.01:
                vote_history.clear()  # Reset votes on silence
                continue
            
            # ---- GATE 2: Voice Activity Detection ----
            # Calculate RMS energy - speech has much higher energy than ambient noise
            rms_energy = np.sqrt(np.mean(audio ** 2))
            if rms_energy < SPEECH_ENERGY_THRESHOLD:
                print(f"No speech detected (RMS: {rms_energy:.4f}) -> Skipping")
                vote_history.clear()  # Reset votes on non-speech
                continue
            
            # Pad to 32000 samples BEFORE feature extraction!
            target_len = 32000
            
            # Apply basic preprocessing (filter only)
            processed = preprocessor.preprocess(audio)
            
            # Pad/Trim to exact length
            if len(processed) < target_len:
                processed = np.pad(processed, (0, target_len - len(processed)))
            else:
                processed = processed[:target_len]
                
            # Extract Features (MFCC)
            features = preprocessor.extract_features(processed)
            
            # Prepare Tensor Input
            input_numpy = features[np.newaxis, np.newaxis, :, :].astype(np.float32)
            input_tensor = torch.from_numpy(input_numpy)
            
            # Inference
            outputs = model_method.execute([input_tensor])
            logits = outputs[0]
            
            if hasattr(logits, 'numpy'):
                logits = logits.numpy()
            
            # Softmax
            exp_logits = np.exp(logits - np.max(logits))
            probs = exp_logits / exp_logits.sum()
            
            if probs.ndim == 2:
                probs = probs[0]
            
            pred_idx = np.argmax(probs)
            confidence = probs[pred_idx]

            classes = ['Pi On', 'Pi Off', 'Background']
            label = classes[pred_idx]
            
            print(f"Scores: On={probs[0]:.2f} | Off={probs[1]:.2f} | Bg={probs[2]:.2f} -> {label} (RMS:{rms_energy:.3f})")

            # ---- GATE 3: Confidence Threshold ----
            if label == 'Background' or confidence < 0.65:
                vote_history.clear()
                continue
            
            # ---- GATE 4: Consecutive Vote System ----
            vote_history.append(label)
            if len(vote_history) > REQUIRED_VOTES:
                vote_history.pop(0)
            
            # Only trigger if the SAME command was predicted N times in a row
            if len(vote_history) == REQUIRED_VOTES and all(v == vote_history[0] for v in vote_history):
                if label == 'Pi On' and led:
                    print("✅ TURNING LED ON (confirmed!)")
                    led.turn_on()
                elif label == 'Pi Off' and led:
                    print("✅ TURNING LED OFF (confirmed!)")
                    led.turn_off()
                vote_history.clear()  # Reset after action
            
    except KeyboardInterrupt:
        print("\nStopping...")
        if led: led.cleanup()
        if mic: mic.terminate()

if __name__ == "__main__":
    main()