# Nationality Detection Model

A desktop computer vision application that detects a person's **nationality**, **emotion**, **age**, and **dress colour** from an uploaded image, applying conditional output rules based on the predicted nationality.

---

## Conditional Prediction Rules

| Detected Nationality | Predictions Displayed |
| :--- | :--- |
| **Indian** | Nationality, Emotion, **Age**, **Dress Colour** |
| **American (US)** | Nationality, Emotion, **Age** |
| **African** | Nationality, Emotion, **Dress Colour** |
| **Other** | Nationality, **Emotion** only |

---

## Tech Stack & Pipeline

* **Face & Torso Localization:** OpenCV (`cv2`) locates the face region and estimates the torso bounding box below it.
* **Nationality, Emotion & Age:** Zero-shot image classification via Hugging Face Transformers (`wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M`) running on PyTorch.
* **Dress Colour:** K-Means clustering (`scikit-learn`) extr* **Dress Coinant BGR colour from the torso crop and maps it to a readable colour name in HSV space.
* **Desktop GUI:** Tkinter interface with image upload, annotated preview (face + torso bounding boxes), and conditional prediction panel.

---

## Project Structure

    Nationality-Detection/
    ├── app.py                     # Application entry point
    ├── detection/
    │   ├── __init__.py
    │   ├── analyzer.py            # TinyCLIP inference & conditional logic
    │   └── color_detector.py      # Torso crop + K-Means HSV colour detection
    ├── gui/
    │   ├── __init__.py
    │   └── interface.py           # Tkinter desktop UI
    ├── requirements.txt
    └── README.md

---

## Setup & Usage

    git clone https://github.com/adityasahu20272-a11y/Nationality-Detection.git
    cd Nationality-Detection
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python app.py

1. Click **Upload Image** and select a portrait photo.
2. On the first run, the TinyCLIP model (~94 MB) downloads automatically from Hugging Face.
3. View the annotated image and conditional predictions in the right panel.
