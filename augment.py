import os
import cv2
import albumentations as A
from tqdm import tqdm

# المسارات
INPUT_DIR = "dataset2"
OUTPUT_DIR = "augmented"
AUG_PER_IMAGE = 5  # عدد الصور الجديدة لكل صورة

# تأكد إن فولدر الإخراج موجود
os.makedirs(OUTPUT_DIR, exist_ok=True)

# حجم الصورة النهائي (اختيار مهم جداً!)
FINAL_SIZE = 224

# Define Augmentation Pipeline
transform = A.Compose([
    A.Resize(256,256),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.7),
    A.Rotate(limit=25, p=0.7),
    A.Blur(p=0.3),
    A.RandomScale(scale_limit=0.2, p=0.5),
    A.HueSaturationValue(p=0.4),
    A.RandomCrop(height=200, width=200, p=0.5),
    A.Resize(FINAL_SIZE, FINAL_SIZE),     # 👈 خطوة مهمة جداً
])

def augment_class_folder(class_folder):
    class_name = os.path.basename(class_folder)
    output_class = os.path.join(OUTPUT_DIR, class_name)
    os.makedirs(output_class, exist_ok=True)

    images = os.listdir(class_folder)

    for img_name in tqdm(images, desc=f"[{class_name}]"):
        img_path = os.path.join(class_folder, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 👈 الأفضل RGB

        for i in range(AUG_PER_IMAGE):
            augmented = transform(image=img)
            aug_img = cv2.cvtColor(augmented['image'], cv2.COLOR_RGB2BGR)

            save_name = f"{img_name.replace('.jpg','')}_aug_{i}.jpg"
            cv2.imwrite(os.path.join(output_class, save_name), aug_img)

def run_all():
    classes = os.listdir(INPUT_DIR)
    for c in classes:
        c_path = os.path.join(INPUT_DIR, c)
        if os.path.isdir(c_path):
            augment_class_folder(c_path)

if __name__ == "__main__":
    run_all()
