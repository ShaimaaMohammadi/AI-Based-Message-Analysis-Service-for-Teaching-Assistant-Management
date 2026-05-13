# TA Allocation Assistant – Message Analysis Pipeline

Core NLP pipeline for analysing Teaching Assistant (TA) messages and converting them into structured JSON commands for downstream scheduling systems.

---

## Structure

src/
├── main.py
├── ingestion.py
├── validate_model.py
├── validate_schema.py
├── nlp/
│ ├── classifier.py
│ └── entity_extractor.py
└── dispatcher/
└── output_generator.py

data/
├── train/TA_Messages_Training_Dataset.xlsx
└── test/TA_Messages_Testing_Dataset.xlsx

models/
reports/
output/

tests/
├── test_classifier.py
├── test_entity_extractor.py
├── test_ingestion.py
├── test_output_generator.py
└── dummy_data/

download_minilm.py


---

## Pipeline

1. Ingest `.xlsx` datasets  
2. Intent classification (MiniLM + SVM)  
3. Entity extraction (spaCy + regex)  
4. Validation and confidence checks  
5. JSON command generation  

---

## Data

**Required columns:** `id`, `text`  
**Training only:** `label`  
Optional fallback columns are supported but not used for model inference.

---

## Download Pre-trained MiniLM Model

The transformer weights (≈ 470 MB) are stored with Git-LFS in a separate repository.  
**One-time download:**

```bash
# 1. Make sure Git-LFS is installed (macOS: brew install git-lfs, Ubuntu: sudo apt install git-lfs, Windows: choco install git-lfs)
git lfs install

# 2. Clone the model repo into the expected location
git clone https://github.com/ShaimaaMohammadi/ta-allocation-assistant-models.git temp_models
mv temp_models/models/miniLM_local models/    # place inside this project
rmdir /s /q temp_models                      # Windows; on macOS/Linux: rm -rf temp_models

(Alternatively, run python download_minilm.py — the script performs the same steps automatically.)
---

## Usage

Train:
```bash
python -m src.main --data data/train/TA_Messages_Training_Dataset.xlsx --train --cv 5
```
Validate:
```bash
python -m src.main --data data/test/TA_Messages_Testing_Dataset.xlsx --validate
```
Inference:
```bash
python -m src.main --data data/test --out output/output.json
```

Output Example:
{
  "intent": "substitution",
  "module": "5CCS2PLD",
  "date": "2026-07-30",
  "ta": "Mia Collins",
  "replacement": "Alex Brown",
  "source_id": 1
}# I-Based-Message-Analysis-Service-for-Teaching-Assistant-Management
# AI-Based-Message-Analysis-Service-for-Teaching-Assistant-Management
