"""
validate_model.py

Runs validation on labelled Excel:
- predict intent
- extract entities
- write JSON report + confusion matrix + cleaned output
"""

import os
import time
import pandas as pd
from tabulate import tabulate

from src.ingestion import preprocess_texts
from src.nlp.classifier import load_model, predict_intent
from src.nlp.entity_extractor import extract_entities
from src.validate_schema import save_validation_report


def validate_model_accuracy(data_folder: str):
    #Evaluate on labelled .xlsx file(s) and save validation artefacts
    start_time = time.time()

    if os.path.isfile(data_folder) and data_folder.endswith(".xlsx"):
        files = [data_folder]
    else:
        files = [os.path.join(data_folder, f) for f in os.listdir(data_folder) if f.endswith(".xlsx")]
    if not files:
        raise FileNotFoundError(f"No Excel files found in {data_folder}")

    dfs = [pd.read_excel(f, engine="openpyxl") for f in files]
    df = pd.concat(dfs, ignore_index=True)

    if "label" not in df.columns:
        raise ValueError("No 'label' column found in validation data.")

    df = preprocess_texts(df)
    texts = df["text_clean"].tolist()
    true_labels = df["label"].astype(str).tolist()

    model = load_model()
    preds, _ = predict_intent(texts, model)

    entities_list = []
    for i, t in enumerate(df["text"].tolist()):
        mod = str(df.at[i, "excel_module"]) if "excel_module" in df.columns else None
        grp = str(df.at[i, "excel_groups"]) if "excel_groups" in df.columns else None
        tms = str(df.at[i, "excel_times"])  if "excel_times"  in df.columns else None
        rms = str(df.at[i, "excel_rooms"])  if "excel_rooms"  in df.columns else None

        ent = extract_entities(
            t,
            excel_module=mod,
            excel_groups=grp,
            excel_times=tms,
            excel_rooms=rms,
        )
        entities_list.append(ent)

    metrics_path, matrix_path, output_path = save_validation_report(
        true_labels, preds, entities_list, gold_excel_path=data_folder
    )

    elapsed = time.time() - start_time

    try:
        from sklearn.metrics import classification_report
        cr = classification_report(true_labels, preds, output_dict=True, digits=4)
        rows = []
        for k, v in cr.items():
            if isinstance(v, dict):
                rows.append([k, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1-score']:.3f}", int(v["support"])])
        print("\nMODEL VALIDATION SUMMARY")
        print("=" * 60)
        print(f"Validation report saved to: {metrics_path}")
        if matrix_path:
            print(f"Confusion matrix saved to: {matrix_path}")
        print(f"Cleaned validation output saved to: {output_path}")
        print(f"Total processing time: {elapsed:.2f} seconds\n")
        print(tabulate(rows, headers=["Label", "Precision", "Recall", "F1-Score", "Support"]))
    except Exception as e:
        print(f"[Warning] Could not produce classification table: {e}")

    return metrics_path, matrix_path, output_path
