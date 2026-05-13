"""
validate_schema.py

Writes evaluation artefacts:
- intent metrics (accuracy + classification report + confusion matrix)
- entity field accuracies (exact-match per field)
"""

import datetime
import json
import os
import re
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import seaborn as sns
from dateutil.parser import parse
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def _normalise(text) -> str:
    #Lowercase + trim + collapse whitespace, NaN-safe
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.strip().lower().rstrip("."))


def _normalise_room(text) -> str:
    #Room normaliser (strip spaces, keep known prefixes)
    text = _normalise(text)
    if not text:
        return ""
    text = text.replace(" ", "")

    for prefix in ("FWB", "BH(S)", "S-"):
        if text.startswith(prefix.lower()):
            return text.upper() if prefix != "S-" else text
        if text.startswith(prefix):
            return text

    return re.sub(r"^[A-Z]+\(S\)", "", text)


def _is_iso_date(s: Optional[str]) -> bool:
    #Return True if string parses as a plausible date
    if not s or not isinstance(s, str):
        return False
    try:
        parsed = parse(s, fuzzy=False)
        return parsed.year >= 1900
    except Exception:
        return False


def _date_match(pred: Optional[str], gold: Optional[str], slack_days: int = 1) -> bool:
    #Exact or ±slack_days match, NaN-safe
    if not pred or not gold or not isinstance(pred, str) or not isinstance(gold, str):
        return pred == gold
    try:
        p = parse(pred, fuzzy=False).date()
        g = parse(gold, fuzzy=False).date()
        return abs((p - g).days) <= slack_days
    except Exception:
        return False


def _safe_first(lst: Optional[List[Any]]) -> Optional[str]:
    #First element or None
    return lst[0] if lst else None


def _split_rooms(val: Any) -> List[str]:
    #Split multi-room gold cells on ';' or ','
    if val is None:
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    return [p.strip() for p in re.split(r"[;,]", s) if p.strip()]


def _entity_scores(gold_rows, pred_entities) -> Dict[str, float]:
    #Exact-match accuracies for: module/date/ta/replacement/groups/times/rooms
    n = len(gold_rows)
    fields = ["module", "date", "ta", "replacement", "groups", "times", "rooms"]
    exact = {f: 0 for f in fields}

    for gold, pred in zip(gold_rows, pred_entities):
        g = _normalise(gold.get("module", ""))
        p = _normalise(_safe_first(pred.get("courses", [])))
        if (g and g == p) or (not g and not p):
            exact["module"] += 1

        g = _normalise(gold.get("date", ""))
        p = _normalise(_safe_first(pred.get("dates", [])))
        if (g and p and _date_match(p, g, 0)) or (not g and not p):
            exact["date"] += 1

        g = _normalise(gold.get("TA_name", ""))
        p = _normalise(pred.get("ta"))
        if (g and g == p) or (not g and not p):
            exact["ta"] += 1

        g = _normalise(gold.get("replacement", ""))
        p = _normalise(pred.get("replacement"))
        if (g and g == p) or (not g and not p):
            exact["replacement"] += 1

        g = _normalise(gold.get("groups", ""))
        p = _normalise(_safe_first(pred.get("groups", [])))
        if (g and g == p) or (not g and not p):
            exact["groups"] += 1

        g = _normalise(gold.get("times", ""))
        p = _normalise(_safe_first(pred.get("times", [])))
        if (g and g == p) or (not g and not p):
            exact["times"] += 1

        gold_rooms = [_normalise_room(r) for r in _split_rooms(gold.get("rooms", ""))]
        pred_rooms = [_normalise_room(r) for r in (pred.get("rooms") or [])]
        gold_rooms = [r for r in gold_rooms if r]
        pred_rooms = [r for r in pred_rooms if r]

        if (gold_rooms and pred_rooms and any(gr == pr for gr in gold_rooms for pr in pred_rooms)) or (not gold_rooms and not pred_rooms):
            exact["rooms"] += 1

    return {f"{k}_acc": exact[k] / n for k in fields}


def save_validation_report(true_labels, preds, entities_list, gold_excel_path: str = None, reports_dir: str = "reports"):
    #Save JSON metrics + confusion matrix + cleaned output JSON
    os.makedirs(reports_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        acc = float(accuracy_score(true_labels, preds))
        cls_report_dict = classification_report(true_labels, preds, output_dict=True, digits=4)
    except Exception as e:
        acc = 0.0
        cls_report_dict = {}
        print(f"[Warning] metrics computation failed: {e}")

    entity_acc = {}
    if gold_excel_path and os.path.isfile(gold_excel_path):
        try:
            import pandas as pd
            df = pd.read_excel(gold_excel_path, engine="openpyxl")
            entity_acc = _entity_scores(df.to_dict(orient="records"), entities_list)
        except Exception as e:
            print(f"[Warning] entity scoring skipped: {e}")

    metrics_path = os.path.join(reports_dir, f"validation_report_{ts}.json")
    with open(metrics_path, "w", encoding="utf8") as fh:
        json.dump(
            {"accuracy": acc, "classification_report": cls_report_dict, "entity_accuracies": entity_acc},
            fh,
            indent=2,
        )

    try:
        matrix = confusion_matrix(true_labels, preds)
        labels = list(cls_report_dict.keys())[:-3] if cls_report_dict else None
        plt.figure(figsize=(8, 6))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=labels, yticklabels=labels)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        matrix_path = os.path.join(reports_dir, f"confusion_matrix_{ts}.png")
        plt.savefig(matrix_path)
        plt.close()
    except Exception as e:
        matrix_path = None
        print(f"[Warning] could not save confusion matrix: {e}")

    cleaned = []
    for pred, ent in zip(preds, entities_list):
        row = {"intent": str(pred)}

        if ent.get("courses"):
            row["module"] = ent["courses"][0]

        if ent.get("dates"):
            date_cand = ent["dates"][0]
            if _is_iso_date(date_cand):
                row["date"] = date_cand

        if ent.get("ta"):
            row["ta"] = ent["ta"]

        if str(pred).lower() == "substitution":
            rep = ent.get("replacement")
            if rep and (not ent.get("ta") or rep.lower() != ent["ta"].lower()):
                row["replacement"] = rep

        cleaned.append(row)

    output_path = os.path.join(reports_dir, f"validation_output_{ts}.json")
    with open(output_path, "w", encoding="utf8") as fh:
        json.dump(cleaned, fh, indent=2, ensure_ascii=False)

    if entity_acc:
        print("\nEntity extraction accuracies")
        print("-" * 30)
        for k, v in entity_acc.items():
            print(f"{k:<22} {v:>6.1%}")

    return metrics_path, matrix_path, output_path
