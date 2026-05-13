from src.dispatcher.output_generator import build_command


def test_scheduling_must_have_proposed_date():
    entities = {
        "courses": ["4CCS1DBS"],
        "dates": ["2026-09-18"],
        "ta": "Mia Allen",
        "proposed_date_column": "2026-09-20",
        "proposed_date": "2026-09-20",
    }

    cmd = build_command("scheduling", entities)

    assert cmd["intent"] == "scheduling"
    assert cmd["module"] == "4CCS1DBS"
    assert cmd["date"] == "2026-09-18"
    assert cmd["proposed_date"] == "2026-09-20"
