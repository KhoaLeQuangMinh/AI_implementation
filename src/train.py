# src/train.py
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

from src.config import CONFIG
from src.dataset import get_dataloaders
from src.model_factory import get_model

def train():
    # Load config
    cfg = CONFIG
    os.makedirs(os.path.dirname(cfg["save_model_path"]), exist_ok=True)

    # Data
    train_loader = get_dataloaders(cfg["train_data_path"], cfg["batch_size"])

    # Model
    model = get_model(cfg["model_name"], cfg["num_classes"])
    model.train()

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])

    # Training loop
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    for epoch in range(cfg["epochs"]):
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['epochs']}"):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{cfg['epochs']}], Loss: {running_loss/len(train_loader):.4f}")

    # Save model
    torch.save(model.state_dict(), cfg["save_model_path"])
    print(f"✅ Model saved to {cfg['save_model_path']}")

if __name__ == "__main__":
    train()
