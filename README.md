# Voice-Controlled LED with ExecuTorch & Raspberry Pi

edge-AI project that enables voice-activated control of a Raspberry Pi's LED. The system detects the keywords "Pi on" and "Pi off" using a quantized PyTorch model exported via **ExecuTorch**

## Features
- **Real-Time Voice Recognition**: Detects custom keywords ("Pi on", "Pi off") within 2-second audio windows.
- **On-Device Inference**: Uses `ExecuTorch` for efficient, low-latency execution on Raspberry Pi (4B/5).
- **Internal LED Control**: Toggles the Raspberry Pi's onboard ACT LED (Green) by default.
- **Data Collection Tools**: Includes a script to easily record your own voice dataset.

## Hardware Requirements
- **Raspberry Pi 4B** or **Raspberry Pi 5**
- **USB Microphone** (Any standard USB audio input device)
- *(Optional)* External LED circuit (requires code modification to use `gpiozero` instead of internal `sysfs` control)

## Software Setup

### 1. System Dependencies
Ensure your Raspberry Pi OS is up to date and install necessary system libraries:
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install python3-pip python3-venv libportaudio2 -y
```

### 2. Python Environment
Create and activate a virtual environment to keep dependencies clean:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install ExecuTorch (Critical Step)
This project relies on **ExecuTorch** for running the `.pte` model file.
*Note: The `executorch` python package must be installed specifically for your architecture.*

Follow the [official ExecuTorch installation guide](https://pytorch.org/executorch/stable/getting-started-setup) or try:
```bash
pip install executorch torchaudio torch numpy librosa soundfile
```
*(If pre-built wheels are not available for your Pi, you may need to build from source or use provided nightly builds.)*

### 4. Install Project Dependencies
```bash
pip install -r requirements.txt
```

## Usage Workflow

### Step 1: Data Collection
Record your own voice samples to create a custom dataset.
```bash
python3 voice-recorder.py
```
- Press `1`: Record "Pi on"
- Press `2`: Record "Pi off"
- Press `3`: Record Background Noise
*Aim for at least 30-50 samples per class for decent accuracy.*

### Step 2: Training & Export
Train the model on your dataset and export it to the `.pte` format for ExecuTorch.
```bash
# Ensure your 'voice_data' folder is populated from Step 1
python3 model_pipeline.py
```
This script will:
1.  Train a simple 2D CNN (90%+ accuracy is typical).
2.  Save the best PyTorch model (`keyword_model.pth`).
3.  Export and quantize the model for ExecuTorch (`keyword_model.pte`).

### Step 3: Deployment (Inference)
Run the inference script on your Raspberry Pi.
```bash
python3 inference.py --model keyword_model.pte
```
- **Listening...**: Speak "Pi on" or "Pi off".
- **Action**: The green ACT LED on your Pi should toggle.
- **Logs**: The terminal will show prediction confidence scores.

## Project Structure
- `voice-recorder.py`: CLI tool for recording audio samples.
- `model_pipeline.py`: Training script. Loads data, trains CNN, exports `.pte` file.
- `inference.py`: Run-time script. Captures audio, preprocesses it, runs model, controls LED.
- `usb_microphone_driver.py`: Handles audio recording via PyAudio/SoundDevice.
- `led_control.py`: Manages the Raspberry Pi's internal LED via `/sys/class/leds/ACT`.

## Troubleshooting

**`ModuleNotFoundError: No module named 'executorch'`**
You must install the ExecuTorch python bindings. This is separate from standard `torch`.

**`Audio too quiet` / `Microphone not found`**
1.  Run `lsusb` to check if your mic is detected.
2.  Run `alsamixer` and increase the capture volume for your USB device.
3.  Ensure you have `portaudio` installed (`sudo apt install libportaudio2`).

**LED not toggling**
By default, this project controls the **internal ACT LED** (green activity light) to avoid wiring.
If you want to use an external GPIO LED, modify `led_control.py` to use `gpiozero.LED(18)`.
