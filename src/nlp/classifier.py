"""
classifier.py

Intent classifier:
- SentenceTransformer embeddings + small rule-feature vector
- LinearSVC trained with CV, then probability-calibrated
- Confidence threshold maps weak predictions to "unknown"
- A few high-precision overrides run before ML
"""

import os
import re
from typing import Iterable, List, Optional, Tuple

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

MODEL_NAME = "models/miniLM_local"
CLF_PATH = "models/intent_classifier.joblib"

_sbert = None


def _contains_room(text: str) -> bool:
    #Heuristic: contains keyword 'room'
    return "room" in text.lower()


def _contains_date_change(text: str) -> bool:
    #Heuristic: suggests rescheduling
    return any(w in text.lower() for w in ["moved to", "postpone", "push back", "resched"])


def _contains_replacement_name(text: str) -> bool:
    #Heuristic: substitution verb near a capitalised token
    return bool(re.search(r"\b(replace|cover|substitute).*\b[A-Z][a-z]+\b", text, re.I))


def _contains_cancel(text: str) -> bool:
    #High-precision cancellation detector; avoids room/online noise
    kw = text.lower()
    if "room" in kw or "online" in kw:
        return False
    return any(w in kw for w in ["cancel", "call off", "won’t run", "not run", "is away", "away on", "won't run"])


def _contains_room_move(text: str) -> bool:
    #Heuristic: room changed/moved
    return bool(re.search(r"\broom\b.*\bmoved to\b|\bmoved to\b.*\broom\b", text, re.I))


def _featurise(texts: List[str]) -> np.ndarray:
    #Create rule-feature vectors to concat with embeddings
    return np.array(
        [
            [
                _contains_room(t),
                _contains_date_change(t),
                _contains_replacement_name(t),
                _contains_cancel(t),
                _contains_room_move(t),
                _contains_room(t) and _contains_date_change(t),
                _contains_room(t) and _contains_date_change(t),
            ]
            for t in texts
        ],
        dtype=float,
    )


_NEG_SCHEDULE = re.compile(r"\b(would it be possible|if possible|could you|can you)\b", re.I)


def _rule_override(text: str, persons: List[str]) -> Optional[str]:
    #High-precision overrides before ML, return label or None
    t = text.lower()

    if any(w in t for w in {"question", "clarify", "focus on", "assessed work", "revision class", "outline", "prepare beforehand"}):
        return "general"

    if any(w in t for w in {"cover for", "take over", "substitute", "act as", "stand in", "takeover"}) and persons:
        return "substitution"

    if _NEG_SCHEDULE.search(text):
        return None

    return None


def get_embedding_model() -> SentenceTransformer:
    #Lazy-load and cache the SentenceTransformer model
    global _sbert
    if _sbert is None:
        _sbert = SentenceTransformer(MODEL_NAME)
    return _sbert


def train_and_save(
    texts: Iterable[str],
    labels: Iterable[str],
    save_path: str = CLF_PATH,
    cv_folds: int = 5,
) -> None:
    #Train with k-fold CV, pick best macro-F1 fold, calibrate, then save
    texts, labels = list(texts), list(labels)
    if len(texts) != len(labels):
        raise ValueError("Size mismatch texts/labels")

    sbert = get_embedding_model()
    X_emb = sbert.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    X_rules = _featurise(texts)
    X = np.hstack([X_emb, X_rules])

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    base_clf = LinearSVC(class_weight="balanced", C=1.0, max_iter=2000)

    f1_macros = []
    estimators = []

    for _, (train_idx, val_idx) in enumerate(cv.split(X, labels), 1):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = np.array(labels)[train_idx], np.array(labels)[val_idx]

        est = clone(base_clf)
        est.fit(X_tr, y_tr)
        y_pred = est.predict(X_val)

        f1_macros.append(f1_score(y_val, y_pred, average="macro", zero_division=0))
        estimators.append(est)

    best_fold_clf = estimators[int(np.argmax(f1_macros))]
    print(f"CV finished – macro-F1: {np.mean(f1_macros):.3f} ± {np.std(f1_macros):.3f}")

    calibrated = CalibratedClassifierCV(best_fold_clf, cv="prefit")
    calibrated.fit(X, labels)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(calibrated, save_path)
    print(f"Best-fold calibrated model saved to {save_path}")


def load_model(path: str = CLF_PATH):
    #Load a saved calibrated model
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at {path}")
    return joblib.load(path)


from .entity_extractor import extract_entities  #local import to avoid circular

_CONF_THRESHOLD = 0.45


def predict_intent(
    texts: Iterable[str],
    model: Optional[CalibratedClassifierCV] = None,
    conf_threshold: float = _CONF_THRESHOLD,
) -> Tuple[List[str], Optional[List[List[float]]]]:
    #Rule overrides first, ML on remainder, low confidence -> 'unknown'
    texts = list(texts)
    if model is None:
        model = load_model()

    preds: List[Optional[str]] = []
    remain_idx, remain_texts = [], []

    for idx, t in enumerate(texts):
        if _contains_cancel(t):
            preds.append("cancellation")
            continue

        persons = extract_entities(t)["persons"]
        rule_label = _rule_override(t, persons)

        if rule_label:
            preds.append(rule_label)
        else:
            preds.append(None)
            remain_idx.append(idx)
            remain_texts.append(t)

    if remain_texts:
        sbert = get_embedding_model()
        X_emb = sbert.encode(remain_texts, convert_to_numpy=True, show_progress_bar=False)
        X_rules = _featurise(remain_texts)
        X = np.hstack([X_emb, X_rules])

        probas = model.predict_proba(X)
        ml_pred = model.predict(X)

        for idx, p, pb in zip(remain_idx, ml_pred, probas):
            preds[idx] = "unknown" if max(pb) < conf_threshold else p

    return [str(p) for p in preds], None
