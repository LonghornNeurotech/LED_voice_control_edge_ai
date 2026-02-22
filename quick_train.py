"""Quick train - skip Optuna, use best known hyperparameters."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from model_pipeline import VoiceClassifier, VoiceDataset, VoicePreprocessor, train_epoch, validate, DATA_DIR
from torch.export import export
from executorch.exir import to_edge
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

device = torch.device('cpu')
preprocessor = VoicePreprocessor(sample_rate=16000, n_mfcc=20)
dataset = VoiceDataset(DATA_DIR, preprocessor)
print(f"Total dataset size: {len(dataset)}")

# Split
val_size = int(0.2 * len(dataset))
train_size = len(dataset) - val_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# Best hyperparameters from last Optuna run
lr = 0.0017
batch_size = 16
dropout_1 = 0.25
dropout_2 = 0.15

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

model = VoiceClassifier(num_classes=3, dropout_1=dropout_1, dropout_2=dropout_2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

best_val_acc = 0.0
for epoch in range(30):
    train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
    val_metrics = validate(model, val_loader, criterion, device)
    
    print(f"Epoch {epoch+1}/30 - "
          f"Train Loss: {train_metrics['loss']:.4f}, "
          f"Train Acc: {train_metrics['accuracy']:.2f}%, "
          f"Val Loss: {val_metrics['loss']:.4f}, "
          f"Val Acc: {val_metrics['accuracy']:.2f}%")
    
    if val_metrics['accuracy'] > best_val_acc:
        best_val_acc = val_metrics['accuracy']
        torch.save(model.state_dict(), 'keyword_model.pth')
        print(f"  -> Saved best model (val acc: {best_val_acc:.2f}%)")

print(f"\nBest val accuracy: {best_val_acc:.2f}%")
model.load_state_dict(torch.load('keyword_model.pth', map_location=device))

# Export to ExecuTorch
print("\nExporting to ExecuTorch...")
model.eval()
example_input = torch.randn(1, 1, 20, 201).to(device)
prog = export(model, (example_input,))
edge_prog = to_edge(prog)
try:
    edge_prog = edge_prog.to_backend(XnnpackPartitioner())
except:
    edge_prog = to_edge(prog)
et_prog = edge_prog.to_executorch()
with open("keyword_model.pte", "wb") as f:
    f.write(et_prog.buffer)
print("🎉 keyword_model.pte saved!")
