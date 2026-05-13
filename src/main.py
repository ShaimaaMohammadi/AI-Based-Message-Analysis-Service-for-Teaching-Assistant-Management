"""
main.py

CLI entry point.
Modes:
- --train    : k-fold training + save model
- --validate : evaluation reports + confusion matrix
- default    : inference -> output JSON commands
"""

import argparse
import glob
import json
import os
import pprint
import time
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd

from src.ingestion import ingest_all_from_folder
from src.nlp.classifier import load_model, predict_intent, train_and_save
from src.nlp.entity_extractor import extract_entities
from src.dispatcher.output_generator import build_command, write_commands_to_file
from src.validate_model import validate_model_accuracy


def convert_numpy_to_python(obj):
    #Make nested dict/list JSON-safe by converting numpy scalars to Python
    if isinstance(obj, dict):
        return {k: convert_numpy_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_to_python(v) for v in obj]
    elif isinstance(obj, np.generic):
        return obj.item()
    return obj


def cleanup_old_outputs(pattern: str = "output_commands_*.json", keep_last: int = 5) -> None:
    #Archive older output JSON files; keep only the most recent N
    files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    old_files = files[keep_last:]
    if not old_files:
        return

    zip_name = f"archived_outputs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
        for f in old_files:
            try:
                zipf.write(f, os.path.basename(f))
                os.remove(f)
                print(f"Compressed and removed: {f}")
            except Exception as e:
                print(f"Could not process {f}: {e}")

    print(f"Archived old output files into {zip_name}")


def run_inference(data_folder: str, out_file: str, model_path: str = None):
    #Ingest -> predict intent -> extract entities -> build commands -> write JSON
    start_time = time.time()

    df = ingest_all_from_folder(data_folder)
    texts = df["text_clean"].tolist()

    model = load_model() if model_path is None else load_model(model_path)
    preds, _ = predict_intent(texts, model)

    commands = []
    for idx, text in enumerate(df["text"].tolist()):
        intent = preds[idx]

        #Optional spreadsheet fallbacks for entity extraction.
        mod = str(df.at[idx, "excel_module"]) if "excel_module" in df.columns else None
        grp = str(df.at[idx, "excel_groups"]) if "excel_groups" in df.columns else None
        tms = str(df.at[idx, "excel_times"])  if "excel_times"  in df.columns else None
        rms = str(df.at[idx, "excel_rooms"])  if "excel_rooms"  in df.columns else None

        entities = extract_entities(
            text,
            excel_module=mod,
            excel_groups=grp,
            excel_times=tms,
            excel_rooms=rms,
        )

        #If dataset contains a proposed_date column, keep it
        if "proposed_date" in df.columns and pd.notna(df.at[idx, "proposed_date"]):
            entities["proposed_date"] = str(df.at[idx, "proposed_date"])[:10]

        meta = {"source_id": int(df.at[idx, "id"])} if "id" in df.columns else {}
        cmd = build_command(intent, entities, metadata=meta)
        commands.append(cmd)

    commands_clean = json.loads(
        json.dumps(commands, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    )
    write_commands_to_file(commands_clean, out_file)

    elapsed = time.time() - start_time
    print(f"JSON output file '{out_file}' created in {elapsed:.2f} seconds.")
    return commands_clean


def main():
    #Parse args and run train/validate/inference
    parser = argparse.ArgumentParser(description="TA Allocation Assistant - Command Processing Pipeline")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_out = f"output_commands_{timestamp}.json"

    parser.add_argument("--data", default="data", help="Folder or .xlsx file containing messages.")
    parser.add_argument("--out", default=default_out, help="JSON output file (auto-timestamped).")
    parser.add_argument("--train", action="store_true", help="Train the model using k-fold cross-validation.")
    parser.add_argument("--validate", action="store_true", help="Validate the model on a hold-out set.")
    parser.add_argument("--cv", type=int, default=5, help="k-fold cross-validation folds (default 5)")
    args = parser.parse_args()

    if args.train:
        print("=" * 70)
        print(f"TRAINING MODE  (k-fold cv={args.cv})")
        print("=" * 70)

        if os.path.isfile(args.data) and args.data.endswith(".xlsx"):
            files = [args.data]
        else:
            files = [os.path.join(args.data, f) for f in os.listdir(args.data) if f.endswith(".xlsx")]
        if not files:
            raise RuntimeError("No .xlsx training files found in provided --data path.")

        dfs = [pd.read_excel(f, engine="openpyxl") for f in files]
        df = pd.concat(dfs, ignore_index=True)

        if "label" not in df.columns:
            raise RuntimeError("Training files must contain a 'label' column.")

        texts = df["text"].astype(str).str.strip().str.lower().tolist()
        labels = df["label"].astype(str).tolist()

        t0 = time.time()
        train_and_save(texts, labels, cv_folds=args.cv)
        print(f"Training completed in {time.time() - t0:.2f} seconds.")
        return

    if args.validate:
        print("=" * 70)
        print("VALIDATION MODE")
        print("=" * 70)

        t0 = time.time()
        metrics_path, matrix_path, output_path = validate_model_accuracy(args.data)
        print(f"Validation files generated in {time.time() - t0:.2f} seconds.")
        return

    commands_clean = run_inference(args.data, args.out)
    print(f"Created {len(commands_clean)} command objects. Example output:")
    pprint.pprint(commands_clean[:2])

    cleanup_old_outputs()


if __name__ == "__main__":
    main()
