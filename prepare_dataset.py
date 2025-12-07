import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_loaders(data_dir, batch_size=32):

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    train_data = datasets.ImageFolder(os.path.join(data_dir), transform=transform)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    print("Classes:", train_data.classes)
    print("Total images:", len(train_data))

    return train_loader, train_data.classes
