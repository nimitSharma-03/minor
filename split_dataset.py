import os
import random
import shutil

# Source folder (all HR images)
source_folder = "data/raw_hr"

# Destination folders
train_folder = "data/train/HR"
val_folder = "data/val/HR"
test_folder = "data/test/HR"

# Get all images
images = os.listdir(source_folder)
random.shuffle(images)

# Split ratios
train_split = int(0.7 * len(images))
val_split = int(0.85 * len(images))

train_images = images[:train_split]
val_images = images[train_split:val_split]
test_images = images[val_split:]

def copy_images(image_list, destination):
    for img in image_list:
        shutil.copy(
            os.path.join(source_folder, img),
            os.path.join(destination, img)
        )

copy_images(train_images, train_folder)
copy_images(val_images, val_folder)
copy_images(test_images, test_folder)

print("Dataset splitting completed.")
print(f"Train images: {len(train_images)}")
print(f"Validation images: {len(val_images)}")
print(f"Test images: {len(test_images)}")