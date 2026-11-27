import os
import copy
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ==============================================================================
# 1. KONFIGURASI & PERSIAPAN DATASET GAMBAR
# ==============================================================================
print("=== [1] MEMUAT DATASET REMPAH (TRANSFER LEARNING MOBILENETV2) ===")
dataset_dir = "dataset_rempah"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Perangkat komputasi digunakan: {device}")

# Transformasi standar untuk MobileNetV2 (ukuran 224x224 & normalisasi ImageNet)
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

full_dataset_train = datasets.ImageFolder(dataset_dir, transform=train_transform)
full_dataset_val = datasets.ImageFolder(dataset_dir, transform=val_transform)

class_names = full_dataset_train.classes
num_classes = len(class_names)
targets = full_dataset_train.targets

print(f"Total gambar: {len(targets)} | Total kelas: {num_classes}")

# Pembagian data 80% Latih dan 20% Uji (Stratified)
indices = list(range(len(targets)))
train_idx, test_idx = train_test_split(
    indices, test_size=0.20, random_state=42, stratify=targets
)

train_dataset = Subset(full_dataset_train, train_idx)
test_dataset = Subset(full_dataset_val, test_idx)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ==============================================================================
# 2. MEMBANGUN MODEL TRANSFER LEARNING (MOBILENETV2)
# ==============================================================================
print("\n=== [2] INISIALISASI ARSITEKTUR MOBILENETV2 ===")
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

# Bekukan layer ekstraksi fitur awal agar pelatihan cepat di CPU
for param in model.features.parameters():
    param.requires_grad = False

# Ganti layer klasifikasi terakhir sesuai jumlah kelas rempah
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

# ==============================================================================
# 3. PROSES PELATIHAN MODEL (5 EPOCH)
# ==============================================================================
print("\n=== [3] MELATIH MODEL JARINGAN SARAF TIRUAN (CNN) ===")
epochs = 5
best_acc = 0.0
best_weights = copy.deepcopy(model.state_dict())

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(train_dataset)

    # Evaluasi pada data uji tiap akhir epoch
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    val_acc = accuracy_score(all_labels, all_preds)
    print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f} - Akurasi Uji: {val_acc*100:.2f}%")

    if val_acc > best_acc:
        best_acc = val_acc
        best_weights = copy.deepcopy(model.state_dict())

model.load_state_dict(best_weights)

# ==============================================================================
# 4. EVALUASI AKHIR & PENYIMPANAN MODEL
# ==============================================================================
model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        y_true.extend(labels.numpy())
        y_pred.extend(preds.cpu().numpy())

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
cm = confusion_matrix(y_true, y_pred)

print(f"\nAKURASI TERBAIK MOBILENETV2: {acc*100:.2f}%")

os.makedirs("models", exist_ok=True)
torch.save({
    "model_state_dict": model.state_dict(),
    "class_names": class_names
}, "models/mobilenet_spices.pth")

summary_df = pd.DataFrame([{
    "Algoritma": "MobileNetV2 (Transfer Learning CNN)",
    "Accuracy": acc,
    "Precision": prec,
    "Recall": rec,
    "F1-Score": f1
}])

joblib.dump({
    "summary_df": summary_df,
    "cm_dict": {"MobileNetV2 (Transfer Learning CNN)": cm},
    "labels": class_names
}, "models/eval_metrics.joblib")

print("Model Deep Learning & metrik evaluasi berhasil disimpan di 'models/'!")