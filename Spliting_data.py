import os
import shutil
import random

source_dir = "/Users/avinashdeenadayalan/Downloads/extracted_images_Symbols"
train_dir = os.path.join(source_dir, "train")
val_dir = os.path.join(source_dir, "val")

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

split_ratio = 0.8  # 80% train, 20% val

for class_name in os.listdir(source_dir):
    class_path = os.path.join(source_dir, class_name)

    # Skip non-directories and already-created train/val folders
    if not os.path.isdir(class_path):
        continue
    if class_name in ['train', 'val']:
        continue

    images = os.listdir(class_path)
    random.shuffle(images)
    split_index = int(len(images) * split_ratio)
    train_imgs = images[:split_index]
    val_imgs = images[split_index:]

    # Create class folders in train and val directories
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)

    for img in train_imgs:
        src = os.path.join(class_path, img)
        dst = os.path.join(train_dir, class_name, img)
        if os.path.isfile(src):  # Ensure it's a file, not a folder
            shutil.copy(src, dst)

    for img in val_imgs:
        src = os.path.join(class_path, img)
        dst = os.path.join(val_dir, class_name, img)
        if os.path.isfile(src):  # Ensure it's a file, not a folder
            shutil.copy(src, dst)

print(" Dataset successfully split into train/ and val/ folders.")
