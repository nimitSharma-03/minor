# Satellite Image Super Resolution (Baseline SR Model)

## Project Overview
This project implements a supervised super-resolution pipeline:
- HR images collected
- LR images generated using bicubic downsampling (4x)
- Model trained to reconstruct HR from LR


## Folder Structure
data/
    train/LR
    train/HR
    val/LR
    val/HR
    test/LR
    test/HR

## Installation
pip install torch torchvision matplotlib tqdm scikit-image pillow

## Train Model
python train.py

## Validate Model (PSNR + SSIM)
python validate.py

## Generate SR for all test images
python inference.py

## Compare Single Image (LR vs SR vs HR)
python compare_results.py