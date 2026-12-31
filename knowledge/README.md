# School AI Project

Three connected intelligent systems built for class (Dr. Dami's project brief). Every system is designed to be **context-aware**.

## The 3 Systems

| # | System | Folder | Status |
| :--- | :--- | :--- | :--- |
| 1 | **Facial Expression / Emotion Detection** (African dataset + augmentation) | [notebooks/01_emotion_detection_colab.ipynb](notebooks/01_emotion_detection_colab.ipynb) | Trained (87.77% test acc) |
| 2 | **Context-Aware Q&A System** (LLM + clean output) | [src/qa_system/](src/qa_system/README.md) | Built — Streamlit + Gemini + RAG (HF Spaces ready) |
| 3 | **AI Text Cleaner** (removes backslashes & funny chars, retains semantics) | [src/text_cleaner/](src/text_cleaner/cleaner.py) | Starter ready |

## Project Structure

```text
school-llm-project/
├── README.md
├── .gitignore
├── requirements.txt
├── notes/
│   ├── 00-project-brief.md     # Dr. Dami's requirements & build order
│   ├── 01-llm-basics.md        # LLMs, exam analogy, tokenizers (BPE)
│   ├── 02-text-cleaner.md      # How System 3 cleans text & preserves meaning
│   ├── 03-emotion-detection.md # System 1 architecture, dataset & cell-by-cell notes
│   ├── 04-testing-own-photo.md # Testing System 1 on your own face (Colab CPU & Mac)
│   ├── 05-moving-to-windows.md # Moving code, model, conversations & apps to Windows
│   └── images/
│       └── test_confusion_matrix.png # MUTFER2024 test confusion matrix (87.8%)
├── src/
│   ├── text_cleaner/           # System 3 — runnable starter (stdlib only)
│   │   └── cleaner.py
│   ├── qa_system/              # System 2 — cloud-ready Q&A app
│   │   ├── README.md           # Setup & Hugging Face Spaces deploy steps
│   │   └── space/              # Self-contained Streamlit Space (app.py, knowledge/, ...)
│   └── emotion_detection/      # System 1 — prediction scripts & setup notes
│       ├── desktop_app.py      # Simple Tkinter GUI: choose photo → emotion + bars
│       ├── predict.py          # Terminal prediction from a single face photo
│       └── README.md
├── notebooks/                  # Jupyter / Google Colab notebooks
└── data/                       # Datasets (ignored by Git)
```

## Quick Start — Run System 3 Right Now

No extra packages needed yet (uses Python's built-in libraries):

```bash
python3 src/text_cleaner/cleaner.py
```

## Quick Start — Test System 1 on Your Own Face

No GPU needed for inference; the saved checkpoint (`best_emotion_model.pt`)
is downloaded from Google Drive into `models/` (gitignored).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 src/emotion_detection/predict.py path/to/your_face.jpg
```

**Desktop app (no terminal args needed):** launch the window and pick a photo:

```bash
python3 src/emotion_detection/desktop_app.py
```

Or double-click `run_emotion_app.command` (macOS) / `run_emotion_app.bat` (Windows).

See [notes/04-testing-own-photo.md](notes/04-testing-own-photo.md) for the
Colab CPU path and tips on framing/cropping selfies.

## Learning Order

1. **System 3 (Text Cleaner)** — pure Python text cleaning & semantic retention check
2. **System 2 (Q&A System)** — context-aware LLM piped into System 3
3. **System 1 (Emotion Detection)** — African facial expression dataset, preprocessing/augmentation, and model fine-tuning (on Google Colab GPU)
