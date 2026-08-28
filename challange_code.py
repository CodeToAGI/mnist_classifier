"""
CodeToAGI — Deep Learning Series
Episode 13 Challenge Solution
MNIST Classifier + extensions (extra layer + AdamW)
Target: 97%+ validation accuracy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import os

# -------------------------------------------------
# 1. Device
# -------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -------------------------------------------------
# 2. Data
# -------------------------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root="./data", train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=1000, shuffle=False, num_workers=0)

# -------------------------------------------------
# 3. Model (Base version from the episode)
# -------------------------------------------------
class MNISTClassifier(nn.Module):
    def __init__(self, extra_layer=False):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        
        if extra_layer:
            self.fc_extra = nn.Linear(128, 64)
            self.fc3 = nn.Linear(64, 10)
        else:
            self.fc_extra = None
            self.fc3 = nn.Linear(128, 10)
            
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = x.view(-1, 784)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        if self.fc_extra is not None:
            x = self.relu(self.fc_extra(x))
            x = self.dropout(x)
        return self.fc3(x)          # no softmax — CrossEntropyLoss handles it


# -------------------------------------------------
# 4. Training & Validation helpers
# -------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    avg_loss = running_loss / len(loader.dataset)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


# -------------------------------------------------
# 5. Full training function
# -------------------------------------------------
def train_model(extra_layer=False, use_adamw=False, epochs=12, lr=0.001):
    model = MNISTClassifier(extra_layer=extra_layer).to(device)
    criterion = nn.CrossEntropyLoss()
    
    if use_adamw:
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        opt_name = "AdamW"
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)
        opt_name = "Adam"
    
    print(f"\n{'='*60}")
    print(f"Training → Extra Layer: {extra_layer} | Optimizer: {opt_name}")
    print(f"{'='*60}")
    
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0
    
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, test_loader, criterion)
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        
        print(f"Epoch {epoch:2d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_mnist.pt")
    
    print(f"Best validation accuracy: {best_acc:.2f}%")
    return model, history, best_acc


# -------------------------------------------------
# 6. Main — run the challenge
# -------------------------------------------------
if __name__ == "__main__":
    # --- Base model (from episode) ---
    model1, hist1, acc1 = train_model(extra_layer=False, use_adamw=False, epochs=12)
    
    # --- Challenge extension 1: Add third hidden layer ---
    model2, hist2, acc2 = train_model(extra_layer=True, use_adamw=False, epochs=12)
    
    # --- Challenge extension 2: Switch to AdamW ---
    model3, hist3, acc3 = train_model(extra_layer=False, use_adamw=True, epochs=12)
    
    # ---------- Plot comparison ----------
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(hist1["val_acc"], label="Base (Adam)", linewidth=2)
    plt.plot(hist2["val_acc"], label="Extra Layer", linewidth=2)
    plt.plot(hist3["val_acc"], label="AdamW", linewidth=2)
    plt.title("Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(hist1["val_loss"], label="Base (Adam)", linewidth=2)
    plt.plot(hist2["val_loss"], label="Extra Layer", linewidth=2)
    plt.plot(hist3["val_loss"], label="AdamW", linewidth=2)
    plt.title("Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("ep13_mnist_results.png", dpi=150, bbox_inches="tight")
    print("\n✓ Plot saved → ep13_mnist_results.png")
    plt.show()
    
    # ---------- Summary ----------
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Base model (Adam)          : {acc1:.2f}%")
    print(f"With third hidden layer    : {acc2:.2f}%")
    print(f"With AdamW                 : {acc3:.2f}%")
    print("="*60)
    print("Post your best accuracy in the YouTube comments!")
