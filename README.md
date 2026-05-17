# FIP Image Editor Pro

A desktop image processing application built with Python, featuring a custom 
graphical interface for image restoration, enhancement, and manipulation.

## Problem Statement
Standard image editors don't expose low-level computer vision filters to users.
FIP Image Editor Pro provides an interactive desktop tool that brings OpenCV-powered
processing to a clean, accessible GUI — built entirely from scratch.

## Tech Stack
- Python, OpenCV, Tkinter, NumPy

## Features
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization) for image enhancement
- **Bilateral Filtering** for edge-preserving noise reduction
- **Basic Noise Reduction** techniques for image restoration
- **Region of Interest (ROI)** selection tools — process specific areas of an image
- **Dynamic RGB Histogram** visualization updated in real time
- Custom-built Tkinter GUI with interactive controls

## Results & Highlights
- Implemented 5+ computer vision filters using OpenCV
- Built fully interactive ROI selection with live histogram feedback
- Designed a clean desktop UI without any external GUI frameworks

## How to Run
```bash
pip install opencv-python numpy pillow
python fip_image_editor.py
```

## Screenshots
<img width="3840" height="2040" alt="Screenshot 2026-01-15 235107" src="https://github.com/user-attachments/assets/390e9e0e-bd9b-44cf-9fd4-dfc7bf92947d" />
<img width="3840" height="2040" alt="Screenshot 2026-01-15 235130" src="https://github.com/user-attachments/assets/0a9fb23e-1f2b-47fa-a907-50fbe8f60b59" />
<img width="3840" height="2040" alt="Screenshot 2026-01-15 235210" src="https://github.com/user-attachments/assets/231cce1c-2c96-47bd-912a-38b128cec6e7" />


## Future Improvements
- Export processed images in multiple formats
- Add deep learning-based denoising (DnCNN)
- Batch processing support
