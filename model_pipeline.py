"""model_pipeline.ipynb


**Workflow:**
1.  Load 2-second `.wav` files.
2.  Convert them to 2D MFCC "images".
3.  Train a Simple 2D CNN to classify them.
4.  Save the quantized model for the Raspberry Pi.

"""

# !pip install librosa soundfile

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import Tuple, Optional
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torch.optim as optim
import matplotlib.pyplot as plt
import scipy.signal
import zipfile
import sys
import optuna
import executorch
from executorch.exir import to_edge
from torch.export import export
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir.backend.backend_api import to_backend


ZIP_FILENAME = 'voice_data.zip'
EXTRACT_DIR = 'voice_data'  # Folder name to extract into

DATA_DIR = os.path.join(os.getcwd(), EXTRACT_DIR)

def extract_zip(zip_path, extract_to):
    if not os.path.exists(zip_path):
        return False

    print(f"Found zip file at: {zip_path}")
    if not os.path.exists(extract_to):
        print(f"   Extracting to '{extract_to}'")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print("   Extraction complete.")
    else:
        print(f"   Folder '{extract_to}' already exists. Skipping extraction.")
    return True

try:
    from google.colab import drive
    print("Detected Google Colab environment.")
    print("   Attempting to mount Google Drive...")
    drive.mount('/content/drive')

    # Check "MyDrive"
    drive_zip_path = f'/content/drive/MyDrive/{ZIP_FILENAME}'

    if extract_zip(drive_zip_path, EXTRACT_DIR):
        # On Colab, usually extract to /content/voice_data
        # But here we extract to current working dir which is /content
        print("Loaded data from Google Drive!")

    else:
        print(f"File '{ZIP_FILENAME}' not found in Google Drive root.")
        raise FileNotFoundError # Fallback to local check

except (ImportError, Exception):
    # --- Attempt 2: Local Directory (Laptop or Colab Upload) ---
    print("\n Checking local directory")
    local_zip_path = os.path.join(os.getcwd(), ZIP_FILENAME)

    if extract_zip(local_zip_path, EXTRACT_DIR):
        print("Loaded data from local directory!")
    else:
        print(f"\ '{ZIP_FILENAME}' not found!")
        print("   - If on Colab: Upload to 'Files' tab OR put in Google Drive.")
        print("   - If Local: Ensure zip is in the same folder as this notebook.")

print(f"\n📂 DATA_DIR is set to: {DATA_DIR}")

"""## Step 2: Audio Preprocessing and Dataset Loading

"""

class AudioPreprocessor:
    """Base class for audio preprocessing."""
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def load_audio(self, file_path: str) -> np.ndarray:
        """Load audio file and resample if necessary."""
        audio, sr = librosa.load(file_path, sr=self.sample_rate)
        return audio

    def normalize(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio signal to [-1, 1] range."""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio

    def trim_silence(self, audio: np.ndarray, top_db: int = 20) -> np.ndarray:
        """Trim silence from beginning and end of audio."""
        trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
        return trimmed

    def butter_bandpass(self, audio, fs, order=5, lowcut=80, highcut=8000):
        nyq = 0.5 * fs
        # Ensure highcut is strictly less than Nyquist frequency
        if highcut >= nyq:
            highcut = nyq - 1.0
            
        low = lowcut / nyq
        high = highcut / nyq
        b, a = scipy.signal.butter(order, [low, high], btype='band')
        y = scipy.signal.lfilter(b, a, audio)
        return y

class VoicePreprocessor(AudioPreprocessor):
    def __init__(self, sample_rate: int = 16000, n_mfcc: int = 20):
        super().__init__(sample_rate)
        self.n_mfcc = n_mfcc

    def preprocess(self, audio: np.ndarray) -> np.ndarray:
        # ONLY apply bandpass filtering. 
        # Normalization and Trimming artificially destroy the natural volume differences 
        # and length of the audio, causing the model to learn the wrong features.
        audio = self.butter_bandpass(audio, self.sample_rate)
        return audio

    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        """Extract MFCC features from audio to create a 2D 'image'."""
        # Baseline feature extraction: MFCCs
        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=400,
            hop_length=160
        )
        return mfccs


class AudioDataset(Dataset):
    def __init__(self, data_dir: str, preprocessor: AudioPreprocessor, transform=None):
        self.data_dir = Path(data_dir)
        self.preprocessor = preprocessor
        self.transform = transform
        self.samples = []
        self.labels = []
        self._load_samples()

    def _load_samples(self):
        """Load all audio samples and their labels."""
        classes = ['pi_on', 'pi_off', 'background']
        label_map = {cls: idx for idx, cls in enumerate(classes)}

        for class_name in classes:
            class_dir = self.data_dir / class_name
            if class_dir.exists():
                for audio_file in class_dir.glob('*.wav'):
                    self.samples.append(str(audio_file))
                    self.labels.append(label_map[class_name])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        audio = self.preprocessor.load_audio(self.samples[idx])
        label = self.labels[idx]
        return audio, label

class VoiceDataset(AudioDataset):
    def __init__(self, data_dir: str, preprocessor: VoicePreprocessor):
        super().__init__(data_dir, preprocessor)
        self.preprocessor = preprocessor
        # Target samples for 2 seconds at 16kHz
        self.target_samples = 32000

    def __getitem__(self, idx):
        audio, label = super().__getitem__(idx)

        # Apply preprocessing (ONLY bandpass)
        processed_audio = self.preprocessor.preprocess(audio)

        # Pad or trim to exact length AFTER preprocessing
        if len(processed_audio) < self.target_samples:
            processed_audio = np.pad(processed_audio, (0, self.target_samples - len(processed_audio)))
        else:
            processed_audio = processed_audio[:self.target_samples]

        features = self.preprocessor.extract_features(processed_audio)

        # Convert to tensor and add Channel dimension for CNN
        # Shape becomes (1, n_mfcc, time_steps)
        features_tensor = torch.FloatTensor(features).unsqueeze(0)

        return features_tensor, label

"""## 2D CNN Architecture

"""

class VoiceClassifier(nn.Module):
    """
    Simple 2D CNN for audio classification.
    Input shape: (batch, 1, n_mfcc, time_steps)
    n_mfcc = 20 (default)
    """
    def __init__(self, num_classes: int = 3, dropout_1: float = 0.5, dropout_2: float = 0.25):
        super(VoiceClassifier, self).__init__()

        # Layer 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Layer 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.flatten = nn.Flatten()

        self.fc1 = nn.Sequential(
            nn.Dropout(dropout_1),  # Add dropout to prevent overfitting
            nn.Linear(in_features=16 * 5 * 50, out_features=128),
            nn.ReLU(),
            nn.Dropout(dropout_2) # Light dropout before final layer
        )

        self.fc2 = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.fc2(x)
        return x

"""## Step 4: Training Pipeline

This section includes the functions for training and validating the model.

"""

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for data, target in dataloader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)

    return {
        'loss': total_loss / len(dataloader),
        'accuracy': 100. * correct / total
    }

def validate(model, dataloader, criterion, device):
    """Validate model."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

    return {
        'loss': total_loss / len(dataloader),
        'accuracy': 100. * correct / total
    }

"""## Step 5: Configuration

Set hyperparameters, define paths, and run training.
"""

# =================================================================
# Hyperparameter Tuning with Optuna
# =================================================================
def run_training():
    # Check data path exists
    if not os.path.isdir(DATA_DIR):
        print(f"Warning: Data directory '{DATA_DIR}' not found. Please upload data.")
        return 

    MODEL_SAVE_PATH = 'keyword_model.pth'
    OPTUNA_TRIALS = 50  # Increased from 20 for deeper hyperparameter search
    VALIDATION_SPLIT = 0.2

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize preprocessing and dataset
    dataset = VoiceDataset(DATA_DIR, VoicePreprocessor())
    preprocessor = VoicePreprocessor(sample_rate=16000, n_mfcc=20)
    dataset = VoiceDataset(DATA_DIR, preprocessor)
    print(f"Total dataset size: {len(dataset)}")

    # Split dataset
    val_size = int(len(dataset) * VALIDATION_SPLIT)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    def objective(trial):
        # 1. Suggest hyperparameters
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        dropout_1 = trial.suggest_float("dropout_1", 0.2, 0.7)
        dropout_2 = trial.suggest_float("dropout_2", 0.1, 0.5)
        epochs = 15  # Keep it shorter for trials to speed it up

        # 2. Setup DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # 3. Initialize Model & Optimizer
        model = VoiceClassifier(num_classes=3, dropout_1=dropout_1, dropout_2=dropout_2).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        # 4. Train Model
        best_val_acc = 0.0
        for epoch in range(epochs):
            train_epoch(model, train_loader, criterion, optimizer, device)
            val_metrics = validate(model, val_loader, criterion, device)
            
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                
            # Report to Optuna for pruning
            trial.report(val_metrics['accuracy'], epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        return best_val_acc

    print(f"\nStarting Optuna Hyperparameter Tuning for {OPTUNA_TRIALS} trials...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=OPTUNA_TRIALS)

    print("\n" + "=" * 60)
    print("Optimization Complete!")
    print(f"Best trial accuracy: {study.best_trial.value:.2f}%")
    print("Best hyperparameters:")
    for key, value in study.best_trial.params.items():
        print(f"  {key}: {value}")
    print("=" * 60)


    print("\nRetraining final model with best hyperparameters for 30 epochs...")
    best_params = study.best_trial.params
    
    train_loader = DataLoader(train_dataset, batch_size=best_params["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=best_params["batch_size"], shuffle=False)
    
    # Reload model with best parameters
    model = VoiceClassifier(
        num_classes=3, 
        dropout_1=best_params["dropout_1"], 
        dropout_2=best_params["dropout_2"]
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=best_params["lr"])
    
    best_val_acc = 0.0
    for epoch in range(60):
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1}/60 - "
              f"Train Loss: {train_metrics['loss']:.4f}, "
              f"Train Acc: {train_metrics['accuracy']:.2f}%, "
              f"Val Loss: {val_metrics['loss']:.4f}, "
              f"Val Acc: {val_metrics['accuracy']:.2f}%")
        
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  -> Saved best model (val acc: {best_val_acc:.2f}%)")

    print(f"\nTraining complete! Final Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {MODEL_SAVE_PATH}")

    # Load the best model weights back in before exporting to ensure we 
    # don't accidentally export a slightly worse model from the very last epoch
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))

    # =================================================================
    # ExecuTorch Export
    # =================================================================
    def export_to_executorch(model, example_input):
        print("\nStarting ExecuTorch export...")
        model.eval()
        
        # 1. Capture the model using torch.export
        print("  -> Tracing model...")
        # We need to use torch.export.export for ExecuTorch
        # Note: strict=True is default, ensure model is traceable
        prog = export(model, (example_input,))
        
        # 2. Lower to Edge
        print("  -> Lowering to Edge IR...")
        edge_prog = to_edge(prog)
        
        # 3. Quantize / Lower to XNNPACK (Optional but recommended for Pi)
        # For simplicity in this first pass, we will try to convert to XNNPACK
        print("  -> Delegating to XNNPACK...")
        try:
             # Identify XNNPACK-compatible subgraphs
            edge_prog = edge_prog.to_backend(XnnpackPartitioner())
        except Exception as e:
            print(f"  ⚠️  XNNPACK delegation failed: {e}")
            print("  ⚠️  Proceeding with standard CPU export (no delegation)...")
            # If delegation fails, we just use the edge program as is (or reload it)
            edge_prog = to_edge(prog)

        # 4. Compile to ExecuTorch program
        print("  -> Compiling to ExecuTorch...")
        et_prog = edge_prog.to_executorch()

        # 5. Save the .pte file
        pte_filename = "keyword_model.pte"
        with open(pte_filename, "wb") as f:
            f.write(et_prog.buffer)
        
        print(f"🎉 ExecuTorch model saved to: {pte_filename}")
        return pte_filename

    # Create dummy input for tracing
    # Shape: (1, 1, 20, 201) - adjust time_steps if needed
    # We need to know the exact input shape the model expects. 
    # The dataset pads to 32000 samples.
    # MFCCs: n_mfcc=20, hop_length=160. 
    # Time steps = 1 + (32000 // 160) = 201.
    example_input = torch.randn(1, 1, 20, 201).to(device)
    
    # Run conversion
    try:
        export_to_executorch(model, example_input)
    except Exception as e:
        print(f"\n❌ ExecuTorch export failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_training()