# Airline Overbooking Dashboard

Python project for a cancellation-aware airline overbooking decision-support system built on the British Airways customer booking dataset.

## What is included
- end-to-end pipeline in `src/` and `main.py`
- Dash dashboard in `app.py`
- styling in `assets/dashboard.css`
- raw data in `data/raw/`
- generated outputs in `outputs/`

## Quick Start
```bash
pip install -r requirements.txt
python main.py
python app.py
```

Open `http://127.0.0.1:8050` in your browser.

## How to run
- `python main.py` rebuilds the cleaned data, features, model outputs, optimization results, and dashboard tables.
- `python app.py` launches the interactive dashboard.

## Notes
- The dashboard depends on files in `outputs/`, so run `python main.py` first if you want to fully regenerate the project.
- Report files and course submission documents are intentionally excluded from the GitHub version of this repo.
