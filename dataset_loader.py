import torch
from torchvision import datasets, transforms
from torchvision.transforms import AutoAugment, AutoAugmentPolicy
from torch.utils.data import DataLoader, random_split

def get_loaders(data_dir="augmented", batch_size=8, test_split=0.2):

    # 🔥 Train Transform (Augmentation قوي جداً)
    train_transform = transforms.Compose([
        transforms.Resize((384, 384)),
        AutoAugment(policy=AutoAugmentPolicy.IMAGENET),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3)
    ])

    # 📌 Test Transform (من غير أي Augmentation)
    test_transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # تحميل الصور كلها بالـ transform الخاص بالتدريب
    full_dataset = datasets.ImageFolder(data_dir, transform=train_transform)

    # تقسيم Train / Test
    total_size = len(full_dataset)
    test_size = int(total_size * test_split)
    train_size = total_size - test_size

    train_data, test_data = random_split(full_dataset, [train_size, test_size])

    # تغيير transform للـ test فقط
    test_data.dataset.transform = test_transform

    # Data Loaders
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    print("✅ Classes:", full_dataset.classes)
    print("📸 Total images:", total_size)
    print(f"📚 Train: {train_size}, Test: {test_size}")

    return train_loader, test_loader, full_dataset.classes

if __name__ == "__main__":
    get_loaders()