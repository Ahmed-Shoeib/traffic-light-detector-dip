# 🚦 Traffic Light Detector – DIP Project

This repository contains a **Digital Image Processing (DIP) course project**
that detects traffic lights and classifies their state (**Red, Yellow, Green**)
using image processing and computer vision techniques.

---

## 📌 Project Overview

The goal of this project is to apply core **Digital Image Processing concepts**
to detect traffic lights from images and determine their current state.
The system processes images using color-based segmentation and feature extraction,
then applies a machine learning model for classification.

---

## 🗂 Project Structure

```

DIP Project/
│
├── dataset/
│   ├── train/
│   │   ├── Red/
│   │   ├── Yellow/
│   │   └── Green/
│   ├── val/
│   │   ├── Red/
│   │   ├── Yellow/
│   │   └── Green/
│   └── test/
│       ├── Red/
│       ├── Yellow/
│       └── Green/
│
├── src/
│   ├── acquisition.py
│   ├── enhancement.py
│   ├── restoration.py
│   ├── segmentation.py
│   ├── features.py
│   └── ml_model.py
│
├── main.py
├── Traffic Light Detection Using DIP.pdf
├── DIP project traffic light.pptx
└── README.md

````

---

## 🛠 Tools & Technologies

- Python
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

---

## ⚙️ How It Works

1. Image acquisition and preprocessing  
2. Image enhancement and restoration  
3. Color-based segmentation  
4. Feature extraction  
5. Machine learning model training  
6. Traffic light state classification (Red / Yellow / Green)

---

## ▶️ How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/YourUsername/traffic-light-detector-dip.git
````

2. Navigate to the project folder:

   ```bash
   cd traffic-light-detector-dip
   ```

3. Run the main file:

   ```bash
   python main.py
   ```

---

## 🎓 Course

**Digital Image Processing (DIP)**
Course Project

---

## 📄 Notes

* The dataset is organized into **train / validation / test** sets.


