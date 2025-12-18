# Sentiment Analysis (TR) — LSTM & BiLSTM

This project trains **LSTM** and **BiLSTM** models for **Turkish sentiment analysis** using an Excel dataset, then saves plots + evaluation reports to `outputs/`.

## What’s in this repo?

- **Main script**: `sentiment_lstm_bilstm.py`
- **Dataset file**: `Duygu_analizi_2.xlsx` (must be in the project root)
- **Dependencies**: `requirements.txt`
- **Outputs**: `outputs/` (plots, confusion matrices, classification reports, metrics summary)

## Prerequisites

- **Python 3.10+** recommended
- `pip` installed (comes with most Python installs)

> Note: `tensorflow` can be large and may take a while to install. On some systems, TensorFlow support depends on your Python version.

## Setup (Virtual Environment + Install Requirements)

### Windows (PowerShell)

From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked, run this (PowerShell only) and try again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows (Command Prompt / CMD)

```bat
python -m venv .venv
.\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux (bash/zsh)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the app (train + evaluate)

Make sure `Duygu_analizi_2.xlsx` is next to `sentiment_lstm_bilstm.py`, then run:

```bash
python sentiment_lstm_bilstm.py
```

The script will:

- print class distribution and metrics to the console
- write evaluation reports and images into `outputs/`

## Dataset format (Excel)

The script expects an Excel file named:

- `Duygu_analizi_2.xlsx`

With these columns:

- **`Cümle`**: the text/sentence
- **`Duygu`**: the label (expected labels include `Pozitif`, `Negatif`, `Nötr`)

If your file/columns are different, update these constants in `sentiment_lstm_bilstm.py`:

- `DATA_PATH`
- `TEXT_COL`
- `LABEL_COL`

## Outputs

After running, check `outputs/` for files like:

- `LSTM_loss.png`, `LSTM_acc.png`
- `BiLSTM_loss.png`, `BiLSTM_acc.png`
- `cm_LSTM.png`, `cm_BiLSTM.png`
- `classification_report_LSTM.txt`, `classification_report_BiLSTM.txt`
- `metrics_summary.csv`

## Troubleshooting

- **`FileNotFoundError: Dataset not found`**: put `Duygu_analizi_2.xlsx` in the project root (same folder as the script).
- **Excel read errors**: `openpyxl` is required (already listed in `requirements.txt`).
- **TensorFlow install issues**: try upgrading pip first (`python -m pip install --upgrade pip`) and ensure you’re using a supported Python version.

## Optional: Git hygiene

If you publish this to GitHub, you typically **should not commit** a virtual environment folder (like `venv/` or `.venv/`). Create the venv locally using the steps above instead.
