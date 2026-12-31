# 03 — System 1: Facial Expression Recognition (MUTFER2024)

## Overview
This system classifies human facial expressions into 7 emotions (*happy, sad, angry, surprised, neutral, disgusted, fearful*) using a **context-aware** model trained on an **African facial expression dataset**.

- **Dataset:** [MUTFER2024](https://doi.org/10.17632/vxtwysdsjw.2) — 13,032 real-world images from 300 African participants (Mangosuthu University of Technology, South Africa).
- **Why this dataset matters:** Most standard emotion datasets (like FER-2013) heavily under-represent African faces, which can lead to poorer accuracy and biased misclassifications on darker skin tones. Training/fine-tuning on MUTFER2024 addresses that gap directly.
- **Notebook:** [01_emotion_detection_colab.ipynb](../notebooks/01_emotion_detection_colab.ipynb)

---

## How the Notebook Works (Cell by Cell)

| Cell | Purpose | What Happens |
| :--- | :--- | :--- |
| **1** | Imports & device | Loads PyTorch and auto-selects the best available hardware (`cuda` GPU, Apple `mps`, or `cpu`). |
| **2** | Project paths | Mounts Google Drive when running on Colab (or uses local folders otherwise) and sets paths for the dataset and saved model. |
| **3** | Dataset extraction | Finds and unzips `MUTFER2024.zip` (including nested zips), then automatically locates the emotion class folders. |
| **4** | Inspection & split | Uses the dataset's existing `train`/`test` split if present, or creates a stratified **70% train / 15% val / 15% test** split. Plots class counts and sample faces. |
| **5** | Preprocessing & augmentation | Applies **grayscaling**, **histogram equalization**, and resizing to `224×224`. Training images also get random crop, horizontal flip, rotation, brightness/contrast jitter, and slight blur. |
| **6** | Model setup | Loads pre-trained **ResNet18** (switchable to **MobileNetV2**), replaces the final layer for 7 emotion classes, and sets up **class-weighted loss** so rarer emotions aren't ignored. |
| **7** | Training loop | Trains for 12 epochs using **AdamW** and a cosine learning-rate schedule. Saves the best-performing checkpoint to `models/best_emotion_model.pt` based on validation accuracy. |
| **8** | Evaluation | Reloads the best checkpoint and evaluates it on the **unseen test set** with a classification report, loss/accuracy curves, and a **confusion matrix**. |
| **9** | Single-image prediction | Utility function `predict_emotion(image_path)` that outputs the predicted emotion and per-class confidence bars for any input photo. |

---

## Key Concepts Used

- **Grayscaling (3-channel):** Removes color variation so the model focuses on facial structure (eyes, brows, mouth). Repeating the grayscale channel 3 times keeps compatibility with pre-trained ImageNet models.
- **Histogram equalization:** Spreads out pixel intensity to boost contrast, making facial landmarks clearer under dim or uneven lighting.
- **Data augmentation (train set only):** Generates realistic variations of training images so the model generalizes better without memorizing exact photos. Validation and test images stay un-augmented so evaluation stays honest.
- **Transfer learning:** Starts from a vision backbone (`ResNet18`) that already understands edges, shapes, and textures instead of learning from scratch, then fine-tunes it on African facial expressions.
- **Class weights:** Penalizes mistakes on smaller emotion classes slightly more, preventing the model from favoring only the largest classes.
- **Stratified split:** Ensures every emotion class appears in roughly the same proportion across train, validation, and test sets.

---

## Results (MUTFER2024 Test Set)

- **Best Validation Accuracy:** `86.70%`
- **Test Accuracy:** `87.77%` (`1,955` unseen test images)
- **Saved Checkpoint:** `models/best_emotion_model.pt` (stored in Google Drive)

| Emotion | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Angry | 0.863 | 0.863 | 0.863 | 277 |
| Disgusted | 0.890 | 0.905 | 0.897 | 241 |
| Fearful | 0.848 | 0.879 | 0.863 | 248 |
| Happy | 0.949 | 0.947 | 0.948 | 337 |
| Neutral | 0.855 | 0.852 | 0.853 | 304 |
| Sad | 0.830 | 0.833 | 0.831 | 275 |
| Surprised | 0.897 | 0.857 | 0.876 | 273 |
| **Macro Avg** | **0.876** | **0.876** | **0.876** | **1955** |
| **Weighted Avg** | **0.878** | **0.878** | **0.878** | **1955** |

Validation and test accuracy sit closely together (`86.70%` vs `87.77%`), and performance is balanced across all 7 classes with no class collapse.

---

## Reproducing Results
1. Open [01_emotion_detection_colab.ipynb](../notebooks/01_emotion_detection_colab.ipynb) in Google Colab with a **T4 GPU** runtime (or locally with PyTorch).
2. Place `MUTFER2024.zip` in `MyDrive/school-llm-project/` (Colab) or `data/` (local).
3. Run all cells top to bottom.
4. Best weights are saved to `models/best_emotion_model.pt` along with class names and preprocessing settings.
