import os
import shutil

# Path to your dataset (change if needed)
source_root = r"C:\Users\hp\Downloads\archive (1)\UCMerced_LandUse"

# Destination folder
destination = "data/raw_hr"

# Allowed image formats
image_extensions = (".png", ".jpg", ".jpeg", ".tif", ".bmp")

# Counter
count = 0

for root, dirs, files in os.walk(source_root):
    for file in files:
        if file.lower().endswith(image_extensions):
            src_path = os.path.join(root, file)
            dst_path = os.path.join(destination, file)

            shutil.copy(src_path, dst_path)
            count += 1
            print(f"Copied: {file}")

print(f"\nTotal images copied: {count}")