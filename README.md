# Hyperbola Detector (GPR Radargram) — YOLO Training, Prediction, Auto-Labeling

This repository contains a small workflow for **hyperbola / utility-like reflection detection** on **GPR radargram images (JPG/PNG)** using **Ultralytics YOLO**.

## Dataset

  You can find the dataset here: https://github.com/irenexychen/gpr-data-classifier

Included scripts:
- `train_hyperbola_detector.py` — Train a YOLO detector (configured for GTX 1650 Ti 4GB).
- `predict.py` — Run inference + optional analysis utilities (threshold tuning, IoU failure analysis, model comparison).
- `auto_labeling.py` — Auto-label a selected batch with a trained model (creates YOLO txt + visualization outputs).

## 1) Environment

### Requirements
- Python 3.10+
- PyTorch + CUDA (optional but recommended)
- Ultralytics YOLO

Additional packages used by `predict.py` / auto-labeling:
- opencv-python, numpy, matplotlib, scipy, scikit-learn

Install:
pip install ultralytics torch opencv-python numpy matplotlib scipy scikit-learn

## 2) Recommended Repo Structure
hyperbola_detector/
  predict.py
  train_hyperbola_detector.py
  auto_labeling.py
  hyperbola_data.yaml
  dataset/
    images/
      train/
      val/
    labels/
      train/
      val/
  runs/      

  ## 3) Dataset Format (YOLO)

For training you need:

    dataset/images/train/*.jpg

    dataset/images/val/*.jpg

    dataset/labels/train/*.txt

    dataset/labels/val/*.txt    
    
Each label txt uses YOLO format: class_id x_center y_center width height
(all normalized 0–1)
