# Detecting Scientific Conflicts with Prompting (Assignment 1)

## Repository Structure
- `data/gold_labels/`: Reference gold-label JSON files for the 3 paper pairs.
- `data/inputs/pairs_abstracts.json`: Input titles and abstracts passed to the LLM.
- `src/run_prompts.py`: Python pipeline executing Strategy 1 (Zero-Shot) and Strategy 2 (Structured CoT).
- `outputs/`: Generated JSON outputs for all 6 runs.
- `report.pdf`: 2-page evaluation report.

## Setup & Reproduction (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GROQ_API_KEY="your_api_key_here"
python src\run_prompts.py