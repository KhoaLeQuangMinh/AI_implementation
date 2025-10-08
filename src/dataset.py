# src/dataset.py
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader

def get_dataloaders(data_path, batch_size):
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor()
    ])

    train_dataset = datasets.CIFAR10(root=data_path, train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    return train_loader
