import json
import os
from datetime import datetime

HISTORY_FILE = "reports/scan_history.json"


def save_to_history(patient_name, xray_type, diagnosis, confidence):
    os.makedirs("reports", exist_ok=True)

    # Load existing history
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            history = json.load(f)
    else:
        history = []

    # Create new entry
    entry = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "patient": patient_name,
        "type": xray_type,
        "diagnosis": diagnosis,
        "confidence": f"{confidence:.2f}%"
    }

    history.append(entry)

    # Save back to file
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=4)


def get_patient_history(patient_name):
    if not os.path.exists(HISTORY_FILE):
        return "No previous history found."

    with open(HISTORY_FILE, "r") as f:
        history = json.load(f)

    # Filter records for this patient
    records = [r for r in history if r['patient'].lower() == patient_name.lower()]
    return records if records else "No previous records for this patient."