import os
import tempfile
import pandas as pd

from src.nlp.classifier import train_and_save, load_model, predict_intent


def _dummy_train_path() -> str:
    #Return the best-available mini training dataset path inside tests/dummy_data
    dummy_dir = os.path.join(os.path.dirname(__file__), "dummy_data")
    candidates = [
        os.path.join(dummy_dir, "mini_train_updated.xlsx"),
        os.path.join(dummy_dir, "mini_train.xlsx"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"No mini training dataset found in {dummy_dir}.")


def test_train_and_predict_smoke():
    df = pd.read_excel(_dummy_train_path(), engine="openpyxl")

    assert {"text", "label"}.issubset(df.columns)

    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(str).tolist()

    min_class = df["label"].value_counts().min()
    cv_folds = 2 if min_class >= 2 else 1
    assert cv_folds >= 2, "Dummy dataset must contain at least 2 samples per label."

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "intent_test.joblib")
        train_and_save(texts, labels, save_path=model_path, cv_folds=cv_folds)

        model = load_model(model_path)
        preds, _ = predict_intent(
            ["Please cancel my class tomorrow."], model
        )

        assert preds[0] == "cancellation"
