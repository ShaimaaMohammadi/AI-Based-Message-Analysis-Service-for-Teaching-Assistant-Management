from src.nlp.entity_extractor import extract_entities


def test_entity_extraction_smoke():
    text = (
        "Hi, this is Mia Allen. "
        "5CCS2SEG on 2026-02-22 from 12:00-14:00 in 1.62 will be covered by Sam Williams."
    )

    ent = extract_entities(text)

    assert ent.get("ta") == "Mia Allen"

    persons = ent.get("persons", [])
    assert "Mia Allen" in persons
    assert "Sam Williams" in persons

    assert "5CCS2SEG" in ent.get("courses", [])
    assert "2026-02-22" in ent.get("dates", [])

    assert ent.get("replacement") == "Sam Williams"
