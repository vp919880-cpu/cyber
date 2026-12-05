# Manglish Early-Warning Shield (student prototype)

## 1. Requirements
- Python 3.10 or newer
- Internet connection only to install the Python packages

## 2. Open the project
Extract the ZIP, open the `manglish_early_warning_shield` folder in VS Code.

## 3. Create and activate a virtual environment

Windows:
```bash
py -m venv venv
venv\\Scripts\\activate
```

Linux / macOS:
```bash
python3 -m venv venv
source venv/bin/activate
```

## 4. Install packages
```bash
pip install -r requirements.txt
```

## 5. Train the demo model
```bash
python train_model.py
```
This creates `model.joblib`.

## 6. Run the website
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

## Project files
- `app.py` - Flask web application
- `train_model.py` - TF-IDF + Logistic Regression training
- `preprocessing.py` - basic text normalization
- `data/messages.csv` - small synthetic demonstration dataset
- `templates/` - HTML pages
- `static/style.css` - page styling

## Dataset warning
The included CSV is only a tiny synthetic dataset to demonstrate the end-to-end code. It is NOT a validated Manglish dataset and must not be used to make real safety decisions. A meaningful academic evaluation requires a larger, carefully labelled, consented and de-identified dataset, reviewed by people familiar with Malayalam/Manglish and safeguarding.

For a report, evaluate per-class precision, recall and F1-score, use a separate held-out test set, and discuss false positives and false negatives. Do not present the demo accuracy as real-world performance.

## Responsible-use requirements
- Analyse only messages supplied with permission.
- Do not scrape private chats or secretly monitor social media accounts.
- Do not store message contents or personal identifiers by default.
- This model is not a diagnosis, a crisis service, or proof that someone is at risk.
- Any real-world response to a concerning signal must be handled by a trained, responsible human using a clear safeguarding process.
- If someone may be in immediate danger, contact local emergency services or seek urgent in-person help.

## Troubleshooting
If `ModuleNotFoundError` appears, activate the virtual environment and run `pip install -r requirements.txt` again.
If the site says the model is not trained, run `python train_model.py` before `python app.py`.
