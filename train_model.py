import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, random_split
import os

# الجهاز
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ============================
# DATA LOADERS
# ============================
def get_loaders(data_dir="augmented", batch_size=16, test_split=0.2):

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])
    
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    total_size = len(dataset)
    test_size = int(total_size * test_split)
    train_size = total_size - test_size
    
    train_data, test_data = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    
    print("\n===== DATA INFO =====")
    print("Classes:", dataset.classes)
    print("Total images:", total_size)
    print("Train:", train_size, "Test:", test_size)
    print("=====================\n")
    
    return train_loader, test_loader, dataset.classes

train_loader, test_loader, classes = get_loaders()

# ============================
# MODEL
# ============================
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

# Freeze كل الطبقات ماعدا آخر بلوك
for name, param in model.named_parameters():
    if "layer4" not in name and "fc" not in name:
        param.requires_grad = False

# FC جديدة
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, len(classes))
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)

# ============================
# TRAINING
# ============================
epochs = 10
best_val_loss = float("inf")
patience = 10
counter = 0

for epoch in range(epochs):
    print(f"===== Epoch {epoch+1}/{epochs} =====")

    # ---------- TRAIN ----------
    model.train()
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

    # ---------- VALID ----------
    model.eval()
    val_loss = 0.0
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_loss /= len(test_loader)
    val_acc = correct / total

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss:   {val_loss:.4f}")
    print(f"Val Acc:    {val_acc*100:.2f}%\n")

    # ---------- SAVE BEST ----------
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        counter = 0
        torch.save(model.state_dict(), "animal_model_best_loss.pth")
        print("💾 Saved BEST model.\n")
    else:
        counter += 1
        if counter >= patience:
            print("⛔ Early Stopping triggered!")
            break
