# 05 — Moving the Project & Conversations to Windows

Everything is saved in GitHub + Google Drive + a local zip, so moving to a
Windows laptop only takes a few steps.

## 1. Get the code (GitHub)

Clone both repos (or just the main one if you only need the project):

```powershell
git clone https://github.com/atmsoft-0/school-llm-project.git
cd school-llm-project
```

Optionally the dedicated Q&A repo (the Streamlit app also auto-deploys from it):

```powershell
git clone https://github.com/atmsoft-0/school-llm-qa.git
```

## 2. Get the trained model checkpoint (NOT in Git)

`best_emotion_model.pt` (43 MB) is gitignored. On Windows:

1. Open Google Drive → `MyDrive/school-llm-project/models/`.
2. Download `best_emotion_model.pt`.
3. Put it in `school-llm-project\models\best_emotion_model.pt` (create the
   `models` folder if needed).

Or copy it via USB from the Mac at
`/Users/t1/Desktop/school-llm-project/models/best_emotion_model.pt`.

## 3. Set up Python on Windows

Install Python 3.11 from https://www.python.org/downloads/ (check
"Add python.exe to PATH"). Then in PowerShell:

```powershell
cd school-llm-project
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Run the systems on Windows

| System | Command (with `.venv` activated) |
| :--- | :--- |
| Emotion desktop app | `python src\emotion_detection\desktop_app.py` — or double-click `run_emotion_app.bat` |
| Emotion terminal prediction | `python src\emotion_detection\predict.py path\to\face.jpg` |
| Text cleaner demo (System 3) | `python src\text_cleaner\cleaner.py` |
| Q&A app (System 2) | Use the live URL **https://raye-llm.streamlit.app** in any browser — nothing to install. For local: create `.env` from `.env.example`, add `GEMINI_API_KEY`, then `streamlit run src\qa_system\space\app.py` |

## 5. Conversation transcript & instructions

The chat transcript is saved on the Mac at
`/Users/t1/Desktop/school-llm-project/conversations/`:

- `2026-12-31-read-only-project-overview.md` — readable transcript
- `2026-12-31-read-only-project-overview.json` — full backup

It is gitignored (private, not on GitHub). To move it:

1. Copy `~/Desktop/school-llm-conversations.zip` from the Mac (also contains
   this guide) via Google Drive / OneDrive / email / USB.
2. Download and unzip on Windows.

To refresh the transcript later on the Mac (or any machine with the OpenCode
database):

```bash
python scripts/export_conversation.py
```

It writes new Markdown + JSON files into `conversations/`.

## 6. Deploying / editing the Q&A app later

- Live app: https://raye-llm.streamlit.app
- GitHub repo: https://github.com/atmsoft-0/school-llm-qa
- Pushing to that repo auto-redeploys the Streamlit app.
- `GEMINI_API_KEY` lives in Streamlit app **Settings → Secrets** (never in
  GitHub). Current default Gemini model: `gemini-3.5-flash-lite`.
- If you edit `notes/*.md` or `README.md`, refresh the copies in
  `src/qa_system/space/knowledge/` and push both repos so the Q&A app knows
  the update.

## 7. Quick sanity check after moving

```powershell
# System 3
python src\text_cleaner\cleaner.py

# System 1 (needs the checkpoint in models\)
python src\emotion_detection\predict.py path\to\face.jpg

# System 2 local index test
python -c "import sys; sys.path.insert(0, 'src/qa_system/space'); from app import load_documents, build_chunks; d=load_documents(); print(len(d), 'docs,', len(build_chunks(d)), 'chunks')"
```
