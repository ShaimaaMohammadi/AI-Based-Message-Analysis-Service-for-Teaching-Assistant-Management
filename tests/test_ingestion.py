import os
from src.ingestion import ingest_all_from_folder


def test_ingestion_preserves_expected_columns():
    dummy_dir = os.path.join(os.path.dirname(__file__), "dummy_data")
    df = ingest_all_from_folder(dummy_dir)

    #Core ingestion fields
    assert "id" in df.columns
    assert "text" in df.columns
    assert "text_clean" in df.columns

    #Full dataset schema
    for col in [
        "label", "module", "date", "TA_name", "replacement",
        "proposed_date", "groups", "times", "rooms"
    ]:
        assert col in df.columns

    #Optional Excel fallback fields
    assert "excel_module" in df.columns or "module" in df.columns
    assert "excel_groups" in df.columns or "groups" in df.columns
    assert "excel_times" in df.columns or "times" in df.columns
    assert "excel_rooms" in df.columns or "rooms" in df.columns
