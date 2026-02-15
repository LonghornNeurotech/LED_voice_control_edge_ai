import sounddevice as sd
import numpy as np
import librosa

class USBMicrophoneDriver:
    def __init__(self, device_index=None, sample_rate=16000):
        # We want model output at 16000, but hardware might force 44100
        self.target_sample_rate = sample_rate
        self.hw_sample_rate = 44100
        self.channels = 1
        
        if device_index is None:
            # Find USB mic automatically
            devices = sd.query_devices()
            usb_indices = [i for i, d in enumerate(devices) if 'USB' in d['name']]
            if usb_indices:
                self.device_index = usb_indices[0]
                print(f"Found USB Microphone(s) at index(es): {usb_indices}. Using index {self.device_index}.")
            else:
                self.device_index = None
        else:
            self.device_index = device_index

    def record_seconds(self, duration):
        # Record at HARDWARE rate (44100)
        recording = sd.rec(int(duration * self.hw_sample_rate), 
                           samplerate=self.hw_sample_rate, 
                           channels=self.channels, 
                           device=self.device_index, 
                           dtype='float32')
        sd.wait()
        
        # Resample to MODEL rate (16000)
        # Flatten to 1D array first
        audio_flat = recording.flatten()
        
        if self.hw_sample_rate != self.target_sample_rate:
            audio_resampled = librosa.resample(audio_flat, orig_sr=self.hw_sample_rate, target_sr=self.target_sample_rate)
            return audio_resampled
        
        return audio_flat

    def terminate(self):
        sd.stop()