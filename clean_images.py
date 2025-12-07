import os
from PIL import Image

DATA_DIR = "augmented"
removed = 0

for folder in os.listdir(DATA_DIR):
    path = os.path.join(DATA_DIR, folder)
    if not os.path.isdir(path):
        continue
    for file in os.listdir(path):
        file_path = os.path.join(path, file)
        try:
            img = Image.open(file_path)
            img.verify()
        except:
            os.remove(file_path)
            removed += 1

print(f"✅ Cleaning done! Removed {removed} corrupted images.")
