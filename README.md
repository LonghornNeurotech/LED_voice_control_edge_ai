# Voice-Controlled LED - Raspberry Pi 4B/5 Edge AI Project

A machine learning project that enables voice-activated LED control using a Raspberry Pi (Compatible with 4B and 5). The system detects the keywords "Pi on" and "Pi off" using a quantized PyTorch model running directly on the Raspberry Pi.

## Overview

This project implements a voice-controlled LED system that:
- Acquires audio signals using a **USB Microphone** (e.g., SunFounder USB 2.0 Mini Microphone)
- Trains a machine learning model to detect "Pi on" and "Pi off" commands
- Runs real-time inference on the Raspberry Pi to control LEDs
- Uses **`gpiozero`** for seamless compatibility with both RPi 4B and RPi 5

## Hardware Requirements

- **Raspberry Pi 4B** OR **Raspberry Pi 5**
- **USB Microphone** (SunFounder USB 2.0 Mini or similar plug-and-play mic)
- **1 LED**
- **1 Resistor** (220Ω - 470Ω)
- **Jumper Wires** & **Breadboard**

## Software Setup

### 1. System Preparation
Ensure your Raspberry Pi OS is up to date.
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install python3-pip python3-venv libportaudio2 -y
```

### 2. Python Environment
It is recommended to use a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
This project uses `gpiozero` which handles the hardware differences between Pi 4 and Pi 5 automatically.
```bash
pip install -r requirements.txt
```
*Note: This will install `lgpio` for Pi 5 support and `RPi.GPIO` for Pi 4 support.*

## Hardware Setup

### LED Connection
- **GPIO Pin**: GPIO 18 (Physical Pin 12 recommended)
- **Circuit**: GPIO 18 → Resistor → LED (+) → LED (-) → GND
- **Note**: You can change the pin number in `led_control.py` if needed.

### Microphone
- Simply plug the USB microphone into any available USB port.
- The system will automatically detect and use the USB audio device.

## Usage

### 1. Verification
Run these quick tests to ensure your hardware is working:

**Test LED:**
```bash
python3 led_control.py
# The LED should blink on and off.
```

**Test Microphone:**
```bash
python3 usb_microphone_driver.py
# Records 2 seconds of audio to 'test_mic.wav'.
# Transfer this file to your computer to listen and verify quality.
```

### 2. Data Collection
Collect your own voice dataset for training.
```bash
python3 voice-recorder.py
```
- Press `1`: Record "Pi on"
- Press `2`: Record "Pi off"
- Press `3`: Record Background Noise
*Aim for at least 25-50 samples per class.*

### 3. Model Training
(Typically done on a laptop/desktop)
```bash
python3 training/training.py --data_dir ./voice_data
```

### 4. Real-Time Inference
Run this on the Raspberry Pi to control the LED with your voice.
```bash
python3 inference.py --model_path model/weights/best_model.pt
```

## Troubleshooting

- **LED not blinking?** 
  - Check your circuit polarity (LED long leg is +).
  - Verify you are using the correct GPIO pin (default 18).
- **Microphone not recording?**
  - Run `lsusb` to verify the Pi sees the device.
  - Check system volume levels with `alsamixer`.
