# 04 — Testing System 1 on Your Own Face

## Why CPU inference is enough
The Colab GPU quota is only needed for **training**. Loading the saved
checkpoint and classifying one photo takes under a second on CPU, so the
Colab free **CPU runtime** (no GPU) works fine.

The checkpoint already stores everything inference needs:
`model_state_dict`, `class_names`, `arch`, `img_size`, `use_grayscale`,
`use_equalize`, and `best_val_acc` — so the dataset does **not** need to be
unzipped or loaded to test a photo.

## Option A — Google Colab (CPU runtime, inference only)
1. Open a new notebook at [colab.research.google.com](https://colab.research.google.com)
   and set **Runtime → Change runtime type → CPU**.
2. Mount Drive, load `MyDrive/school-llm-project/models/best_emotion_model.pt`,
   rebuild the ResNet18 architecture (`weights=None`), load the state dict,
   and reuse the notebook's preprocessing (grayscale → histogram equalize →
   resize 224×224 → normalize → tensor).
3. Upload a photo with `google.colab.files.upload()` and print the predicted
   emotion plus the 7-class confidence bars.

> Note: use `torch.load(..., weights_only=False)` on newer PyTorch versions,
> because the checkpoint contains a Python list of class names.

## Option B — Locally on Mac
1. Download `best_emotion_model.pt` from Google Drive
   (`MyDrive/school-llm-project/models/`) into `models/` in this project.
   It is gitignored, so it stays out of GitHub.
2. Create a virtual environment and install inference dependencies:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the prediction script on a photo:
   ```bash
   python src/emotion_detection/predict.py path/to/your_face.jpg
   ```
   On Apple Silicon PyTorch will use the `mps` device automatically.

## Tips for better results
- **Tightly crop the face** so it fills most of the frame (training images
  are close-up faces).
- Use a **frontal, well-lit** face with no sunglasses or hat.
- **Exaggerate the expression** (e.g. deep scowl and furrowed brows for
  anger) — dataset participants posed archetypal expressions.
- Look at the full confidence list, not just the top label: if the true
  class is a close second, the model is borderline rather than clueless.

## Observation: anger was under-detected on a selfie
When testing with a personal photo, the model did not recognise the user's
angry expression. This is a normal out-of-distribution issue, not a broken
model:
- On the MUTFER2024 test set, `angry` still had precision/recall ≈ 0.863
  (see the confusion matrix in `notes/images/test_confusion_matrix.png`).
- Natural selfie expressions are subtler than the posed dataset faces.
- `angry` shares brow/mouth cues with `disgusted`, `fearful`, and `neutral`,
  and grayscale + histogram equalization removes some color cues.
- Framing (small face in a wide selfie) and the limited pool of 300
  participants can also lower accuracy on a new person.

## Test Confusion Matrix
The 87.8% MUTFER2024 test confusion matrix uploaded via GitHub is saved at
`notes/images/test_confusion_matrix.png`. Main off-diagonal confusions:
- Angry misread as Sad (14) and Disgusted (9)
- Sad misread as Neutral (19) and Angry (14)
- Surprised misread as Fearful (18)
- Neutral misread as Sad (16)

## Ideas for improvement
- Add automatic face detection + cropping (e.g. MTCNN, MediaPipe, face_recognition)
  before running the classifier on selfies.
- Collect a few labelled selfies (or classmate photos) and fine-tune or
  evaluate on them to measure real-world accuracy.
- Report the out-of-distribution result honestly in the write-up: it shows
  understanding of dataset bias and model limits.
