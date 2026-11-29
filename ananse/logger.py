"""Case logger: one CSV row per photo, so we can evaluate the agent later.

Plain English:
    Every time the agent makes a decision we append ONE line to logs/cases.csv.
    We store only numbers and labels - NO names, phone numbers, locations or
    images. That keeps farmers' privacy safe.

Columns:
    timestamp, case_id, crop, blur, brightness, top_label, confidence, action, reason

case_id is a random 8-character code made for each photo (e.g. "3f9a1c07"). It
identifies the CASE, not the person, so a decision shown on screen can be found
in the log. reason is the rule that fired: blurry / too_dark / too_bright /
confident / low_confidence.
"""

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path

LOG_COLUMNS = [
    "timestamp", "case_id", "crop", "blur", "brightness",
    "top_label", "confidence", "action", "reason",
]

# The web app can handle two farmers at the same moment; the lock stops their
# rows from getting mixed up in the file.
_lock = threading.Lock()


def _fmt(value, digits):
    """Round numbers for a tidy file; write empty text for missing values."""
    return "" if value is None else round(float(value), digits)


def log_case(log_path, crop, blur, brightness, top_label, confidence, action,
             reason="", case_id=""):
    """Append one row to the CSV at `log_path` (creating it with a header)."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "case_id": case_id,
        "crop": crop,
        "blur": _fmt(blur, 2),
        "brightness": _fmt(brightness, 2),
        "top_label": top_label or "",
        "confidence": _fmt(confidence, 4),
        "action": action,
        "reason": reason,
    }
    with _lock:
        is_new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if is_new:
                writer.writeheader()
            writer.writerow(row)
