"""
entity_extractor.py

Hybrid entity extraction (spaCy NER + regex + Excel fallbacks).
Extracts: courses, dates, times, rooms, groups, ta, replacement.
"""

from typing import Any, Dict, List, Optional
import re
import spacy
from datetime import datetime

try:
    from dateparser import parse as dateparser_parse
except Exception:
    dateparser_parse = None


_nlp = None


def _get_nlp():
    #Lazy spaCy loader: en_core_web_trf if available, else en_core_web_sm
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_trf")
        except OSError:
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


COURSE_PATTERN = re.compile(r"\b(\d?[A-Z]{2,7}\d{1,3}(?:[_\.][A-Z0-9]{2,})*[A-Z0-9]{0,20})\b", re.I)
WDAY_DAY_MON = re.compile(r"\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*\s+(\d{1,2})\s+([A-Z][a-z]{2})\b")

REPLACEMENT_VERBS = {
    "replace", "substitute", "cover", "swap", "take over", "takeover",
    "stand in", "step in", "covering", "covering for", "takeover for"
}

GROUP_PATTERN = re.compile(r"\b(?:groups?|grp|g|smg)\s*[\\/]?\s*(\d{1,2})\b", re.I)
SMG_PATTERN = re.compile(r"\b(SmG|PracTut|Prac|LGT|SGT)\s*/\s*([0-9]{1,2})\b", re.I)

_HH = r"(?:[01]?\d|2[0-3])"
_MM = r"(?:[0-5]\d)"

TIME_PATTERN = re.compile(
    rf"""
    \b
    (?P<sh>{_HH})
    (?:\s*:\s*(?P<sm>{_MM}))?
    \s*(?P<sampm>[ap]m)?
    \s*[-–—]\s*
    (?P<eh>{_HH})
    (?:\s*:\s*(?P<em>{_MM}))?
    \s*(?P<eampm>[ap]m)?
    \b
    """,
    re.IGNORECASE | re.VERBOSE
)

TIME_CUE = re.compile(r"\b(from|between|at|time|slot|session|tutorial|lab|lecture|starts?|starting|ending|end|until|to)\b", re.I)
MONTH_CUE = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)\b", re.I)
ISO_DATE_CUE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
SLASH_DATE_CUE = re.compile(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b")

SINGLE_RANGE_PATTERN = re.compile(
    r"^\s*(\d{1,2})(?::([0-5]\d))?\s*([ap]m)?\s*[-–—]\s*(\d{1,2})(?::([0-5]\d))?\s*([ap]m)?\s*$",
    re.I
)

ROOM_PATTERN = re.compile(
    r"\b(?:room\s*)?(?:(FWB|BH\(S\)|S-|BLDG)?\s*)?([A-Z]?\d{1,2}(?:\.\d{1,2})?[A-Z]?)\b",
    re.I
)

SELF_ID_PATTERNS = [
    re.compile(r"\bthis is\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", re.I),
    re.compile(r"\bI am\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", re.I),
    re.compile(r"\bit'?s\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", re.I),
    re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+here\b", re.I),
]

GREET_PREFIX = re.compile(r"^(dear|hi|hello)\s+", re.I)

_BAD_TRAILING = re.compile(r"(?i)(?:\s*[-:,\s]*(?:cancellation|sorry|change|thanks|regards|hi|hello).*$)")
_BLACK_LIST = {"team", "coordinator", "all", "everyone", "that session", "the class", "slot", "my class", "the tutorial"}
_FIRST_PERSON = re.compile(r"^hi[\s,]*this is ([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", re.I)


def _time_match_has_good_context(text: str, start: int, end: int) -> bool:
    #Reject date-like windows, require a nearby time cue
    left = max(0, start - 18)
    right = min(len(text), end + 18)
    window = text[left:right]
    if MONTH_CUE.search(window) or ISO_DATE_CUE.search(window) or SLASH_DATE_CUE.search(window):
        return False
    return bool(TIME_CUE.search(window))


def _clean_name(name: str) -> str:
    #Strip greetings/closings and drop generic tokens
    if not name:
        return ""
    n = GREET_PREFIX.sub("", name.strip())
    n = _BAD_TRAILING.sub("", n)
    return "" if n.lower() in _BLACK_LIST else n


def _clean_rooms(raw_rooms: List[str]) -> List[str]:
    #Room de-dup & remove inner spaces
    return list(dict.fromkeys(r.replace(" ", "") for r in raw_rooms if r))


def _looks_like_room(r: str) -> bool:
    #Keep prefixed rooms (FWB/BH(S)/S-) or dot rooms (e.g., 2.10)
    r = (r or "").replace(" ", "")
    if re.match(r"^(FWB|BH\(S\)|S-)\d", r, re.I):
        return True
    return bool(re.match(r"^\d{1,2}\.\d{1,2}$", r))


def _infer_year_for_date(dt_month: int, dt_day: int, prefer_future: bool = True) -> int:
    #Infer year for month/day without year, past dates roll to next year
    today = datetime.today()
    candidate = datetime(year=today.year, month=dt_month, day=dt_day)
    if candidate < today:
        candidate = candidate.replace(year=today.year + 1)
    return candidate.year


def _parse_wday_day_mon(text: str) -> Optional[str]:
    #Parse 'Mon 12 Feb' style into ISO date with inferred year
    m = WDAY_DAY_MON.search(text)
    if not m:
        return None
    _, day_s, mon_s = m.groups()
    try:
        day = int(day_s)
        month = datetime.strptime(mon_s, "%b").month
        year = _infer_year_for_date(month, day, prefer_future=True)
        return datetime(year=year, month=month, day=day).date().isoformat()
    except Exception:
        return None


def _parse_dates_with_dateparser(text: str) -> List[str]:
    #Soft fallback via dateparser (if installed)
    if dateparser_parse is None:
        return []
    found: List[str] = []
    for c in re.split(r"[;,]|\bon\b|\bfor\b", text):
        c = c.strip()
        if not c:
            continue
        dt = dateparser_parse(c, settings={"PREFER_DATES_FROM": "future"})
        if dt:
            iso = dt.date().isoformat()
            if iso not in found:
                found.append(iso)
    return found


def _normalise_time(
    start_h: str,
    start_m: Optional[str],
    start_ampm: Optional[str],
    end_h: str,
    end_m: Optional[str],
    end_ampm: Optional[str],
    max_duration_minutes: int = 360,
) -> Optional[str]:
    #Return 'HH:MM-HH:MM' or None if invalid/backwards/unrealistic
    def _to_int(x: Optional[str], default: int = 0) -> int:
        return int(x) if x is not None and str(x).strip() != "" else default

    sh, sm = _to_int(start_h), _to_int(start_m, 0)
    eh, em = _to_int(end_h), _to_int(end_m, 0)

    if not (0 <= sh <= 23 and 0 <= eh <= 23 and 0 <= sm <= 59 and 0 <= em <= 59):
        return None

    if start_ampm and not end_ampm:
        end_ampm = start_ampm
    if end_ampm and not start_ampm:
        start_ampm = end_ampm

    def to24(h: int, m: int, ampm: Optional[str]) -> tuple[int, int]:
        if ampm:
            a = ampm.lower()
            if a == "pm" and h != 12:
                h += 12
            if a == "am" and h == 12:
                h = 0
        return h, m

    sh24, sm24 = to24(sh, sm, start_ampm)
    eh24, em24 = to24(eh, em, end_ampm)

    start_total = sh24 * 60 + sm24
    end_total = eh24 * 60 + em24

    if end_total < start_total:
        if start_ampm and end_ampm and start_ampm.lower() == "am" and end_ampm.lower() == "am":
            eh_try, em_try = to24(eh, em, "pm")
            end_try_total = eh_try * 60 + em_try
            if 0 < (end_try_total - start_total) <= 240:
                eh24, em24 = eh_try, em_try
                end_total = end_try_total
            else:
                return None
        else:
            return None

    duration = end_total - start_total
    if duration <= 0 or duration > max_duration_minutes:
        return None

    return f"{sh24:02d}:{sm24:02d}-{eh24:02d}:{em24:02d}"


def _normalise_time_range_string(s: str) -> Optional[str]:
    #Normalise a single Excel time-range cell if it matches the expected pattern
    if not s:
        return None
    m = SINGLE_RANGE_PATTERN.match(s.strip())
    if not m:
        return None
    return _normalise_time(m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), m.group(6))


def _extract_replacement_by_rule(doc, text: str, persons: List[str]) -> Optional[str]:
    #Extract replacement name around substitution verbs, avoids room contexts
    if "room" in text.lower():
        return None

    for token in doc:
        lemma = token.lemma_.lower()
        if lemma in REPLACEMENT_VERBS or token.text.lower() in REPLACEMENT_VERBS:
            for child in token.children:
                if child.dep_ in ("dobj", "pobj", "iobj", "dative"):
                    span = doc[child.left_edge.i: child.right_edge.i + 1]
                    for ent in doc.ents:
                        if ent.label_ == "PERSON" and ent.start <= span.start and ent.end >= span.end:
                            cand = _clean_name(ent.text)
                            if cand and cand.lower() not in _BLACK_LIST:
                                return cand
                if child.dep_ == "prep" and child.text.lower() in ("with", "by", "for"):
                    for pobj in child.children:
                        if pobj.dep_ == "pobj":
                            span = doc[pobj.left_edge.i: pobj.right_edge.i + 1]
                            for ent in doc.ents:
                                if ent.label_ == "PERSON" and ent.start <= span.start and ent.end >= span.end:
                                    cand = _clean_name(ent.text)
                                    if cand and cand.lower() not in _BLACK_LIST:
                                        return cand

    for pattern in [
        r"\b(?:replace|substitute|swap).*with\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
        r"\b(?:cover(?:ing)?|by)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
        r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+for\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
    ]:
        m = re.search(pattern, text, re.I)
        if m:
            cand = _clean_name(m.group(1))
            if cand and cand.lower() not in _BLACK_LIST:
                for ent in doc.ents:
                    if ent.label_ == "PERSON" and cand.lower() in ent.text.lower():
                        return cand
    return None


def _pick_ta_signature_fallback(text: str, persons: List[str]) -> Optional[str]:
    #Use last non-empty line as a signature-style TA fallback
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    last = lines[-1]
    m = re.match(r"^([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})", last)
    return _clean_name(m.group(1)) if m else None


def extract_entities(
    text: str,
    excel_module: str = None,
    excel_groups: str = None,
    excel_times: str = None,
    excel_rooms: str = None,
) -> Dict[str, Any]:
    #Extract entities from text, use excel_* fallbacks only when needed
    nlp = _get_nlp()
    doc = nlp(text)

    entities: Dict[str, Any] = {
        "persons": [],
        "ta": None,
        "replacement": None,
        "courses": [],
        "dates": [],
        "raw_ents": [],
        "groups": [],
        "times": [],
        "rooms": [],
    }

    #PERSON list for TA/replacement heuristics
    for ent in doc.ents:
        entities["raw_ents"].append({"text": ent.text, "label": ent.label_})
        if ent.label_ == "PERSON":
            cleaned = _clean_name(ent.text)
            if cleaned and cleaned.lower() not in _BLACK_LIST:
                entities["persons"].append(cleaned)

    #Light name merging & de-dup
    merged = []
    for p in entities["persons"]:
        if "-" in p and not p.endswith("-"):
            merged.append(p)
        else:
            m = re.search(r"^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", p)
            if m:
                merged.append(m.group(0))
    entities["persons"] = list(dict.fromkeys(merged))

    #courses
    for m in COURSE_PATTERN.finditer(text):
        code = m.group(1).strip()
        if re.search(r"\d", code) and len(code) >= 3:
            code_u = code.upper()
            if code_u not in entities["courses"]:
                entities["courses"].append(code_u)
    if not entities["courses"] and excel_module:
        entities["courses"] = [excel_module.upper()]

    #groups
    for m in GROUP_PATTERN.finditer(text):
        num = m.group(1)
        entities["groups"].append(f"Group {num}" if len(num) <= 2 else f"SmG/{num}")
    for m in SMG_PATTERN.finditer(text):
        entities["groups"].append(f"{m.group(1)}/{m.group(2)}")
    if not entities["groups"] and excel_groups and str(excel_groups).lower() != "nan":
        entities["groups"] = [excel_groups]

    #times
    for m in TIME_PATTERN.finditer(text):
        if not _time_match_has_good_context(text, m.start(), m.end()):
            continue
        norm = _normalise_time(
            m.group("sh"), m.group("sm"), m.group("sampm"),
            m.group("eh"), m.group("em"), m.group("eampm"),
        )
        if norm:
            entities["times"].append(norm)
    if not entities["times"] and excel_times and str(excel_times).lower() != "nan":
        cand = _normalise_time_range_string(str(excel_times))
        if cand:
            entities["times"] = [cand]

    #rooms
    raw_rooms, prefixes = [], []
    for m in ROOM_PATTERN.finditer(text):
        raw_rooms.append(m.group(2))
        prefixes.append(m.group(1))

    rooms: List[str] = []
    for r, prefix in zip(raw_rooms, prefixes):
        r = (r or "").replace(" ", "")
        if prefix:
            prefix = prefix.replace(" ", "")
            rooms.append(f"{prefix}{r}" if prefix in {"FWB", "BH(S)", "S-"} else r)
        else:
            rooms.append(r)

    rooms = [r for r in rooms if _looks_like_room(r)]
    entities["rooms"] = _clean_rooms(rooms)
    if not entities["rooms"] and excel_rooms and str(excel_rooms).lower() != "nan":
        entities["rooms"] = [excel_rooms]

    #dates
    dates_found: List[str] = []
    for m in WDAY_DAY_MON.finditer(text):
        try:
            day = int(m.group(2))
            month = datetime.strptime(m.group(3), "%b").month
            year = _infer_year_for_date(month, day, prefer_future=True)
            dates_found.append(datetime(year=year, month=month, day=day).date().isoformat())
        except Exception:
            continue

    for iso in re.findall(r"\b(20\d{2}-\d{2}-\d{2})\b", text):
        if iso not in dates_found:
            dates_found.append(iso)

    from_to = re.search(r"from\s+(.*?)\s+to\s+(.*?)(?:[\.,;]|$)", text, re.I)
    if from_to:
        left, right = from_to.group(1), from_to.group(2)
        left_iso = _parse_wday_day_mon(left) or (
            dateparser_parse(left).date().isoformat() if dateparser_parse and dateparser_parse(left) else None
        )
        right_iso = _parse_wday_day_mon(right) or (
            dateparser_parse(right).date().isoformat() if dateparser_parse and dateparser_parse(right) else None
        )
        if right_iso and right_iso not in dates_found:
            dates_found.insert(0, right_iso)
        if left_iso and left_iso not in dates_found:
            dates_found.append(left_iso)

    if not dates_found:
        wday_iso = _parse_wday_day_mon(text)
        if wday_iso:
            dates_found.append(wday_iso)

    if not dates_found and dateparser_parse:
        for d in _parse_dates_with_dateparser(text):
            if d not in dates_found:
                dates_found.append(d)

    entities["dates"] = list(dict.fromkeys(dates_found))

    #TA
    ta_candidate = None
    for pat in SELF_ID_PATTERNS:
        m = pat.search(text)
        if m:
            cand = _clean_name(m.group(1))
            if cand:
                ta_candidate = cand
                break
    if not ta_candidate:
        fp = _FIRST_PERSON.search(text)
        if fp:
            ta_candidate = _clean_name(fp.group(1))
    if not ta_candidate:
        for p in entities["persons"]:
            cand = _clean_name(p)
            if cand:
                ta_candidate = cand
                break
    if not ta_candidate:
        ta_candidate = _pick_ta_signature_fallback(text, entities["persons"])
    entities["ta"] = ta_candidate

    #replacement (no self-substitution)
    replacement = _extract_replacement_by_rule(doc, text, entities["persons"])
    if replacement and entities["ta"] and replacement.lower() == entities["ta"].lower():
        for p in entities["persons"]:
            if p.lower() != entities["ta"].lower():
                replacement = p
                break
        else:
            replacement = None
    if replacement and replacement.lower() in {"the class", "that slot", "session", "my class"}:
        replacement = None
    entities["replacement"] = replacement

    #De-dup and compact
    for k in ("persons", "courses", "dates", "groups", "times", "rooms"):
        if k in entities:
            entities[k] = list(dict.fromkeys(entities[k]))
    for k in ("groups", "times", "rooms"):
        if not entities.get(k):
            entities.pop(k, None)

    return entities
