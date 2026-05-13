"""
output_generator.py

Converts intent + entities into a compact command dict and writes JSON.
"""

from typing import Any, Dict, List
import json
import os


def build_command(intent: str, entities: Dict[str, Any], metadata: Dict[str, Any] = None) -> Dict[str, Any]:
    #Build a single command, scheduling requires proposed_date, substitution may include replacement
    cmd: Dict[str, Any] = {"intent": str(intent)}

    courses = entities.get("courses") or []
    if courses:
        cmd["module"] = courses[0]

    dates = entities.get("dates") or []
    if dates:
        d = dates[0]
        if isinstance(d, str) and len(d) >= 8:
            cmd["date"] = d

    if intent.lower() == "scheduling":
        col_date = entities.get("proposed_date_column")
        if col_date:
            cmd["proposed_date"] = col_date
        elif dates:
            cmd["proposed_date"] = dates[0]
        else:
            raise RuntimeError(
                "Scheduling message must contain a proposed_date.\n"
                f"Entities found: {entities}"
            )

    ta = entities.get("ta")
    if ta:
        cmd["ta"] = ta

    replacement = entities.get("replacement")
    if str(intent).lower() == "substitution" and replacement:
        if not ta or replacement.lower() != ta.lower():
            cmd["replacement"] = replacement

    #Optional rich fields (if extracted)
    for k in ("groups", "times", "rooms"):
        if k in entities and entities[k]:
            cmd[k] = entities[k]

    if metadata:
        for k, v in metadata.items():
            if k not in cmd:
                cmd[k] = v
            else:
                cmd.setdefault("meta", {})[k] = v

    return cmd


def write_commands_to_file(commands: List[Dict[str, Any]], out_file: str) -> None:
    #Write commands to JSON (UTF-8, pretty)
    parent = os.path.dirname(out_file) or "."
    os.makedirs(parent, exist_ok=True)
    with open(out_file, "w", encoding="utf8") as fh:
        json.dump(commands, fh, indent=2, ensure_ascii=False)
    print(f"Wrote {len(commands)} commands to {out_file}")
