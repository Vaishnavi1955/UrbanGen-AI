import os
import json
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

from src.utils.config import get_project_root

AUDIT_LOG_FILE = "audit_log.json"

def log_planning_event(
    event_type: str,
    user_parameters: Dict[str, Any],
    dataset_versions: Dict[str, Any],
    model_versions: Dict[str, Any],
    random_seed: int,
    constraints: Dict[str, Any],
    weights: Dict[str, float],
    evaluation_results: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None
) -> str:
    """
    Logs an immutable provenance record for a candidate plan generation or evaluation event.
    Returns unique audit log entry ID.
    """
    root = get_project_root()
    log_path = root / AUDIT_LOG_FILE

    entry_id = f"URBAN-AUDIT-{uuid.uuid4().hex[:10].upper()}"
    timestamp = datetime.now(timezone.utc).isoformat()

    record = {
        "audit_id": entry_id,
        "timestamp_utc": timestamp,
        "event_type": event_type,
        "user_parameters": user_parameters,
        "dataset_versions": dataset_versions,
        "model_versions": model_versions,
        "random_seed": random_seed,
        "constraints": constraints,
        "mcda_weights": weights,
        "evaluation_results": evaluation_results,
        "metadata": metadata or {}
    }

    # Load existing logs
    existing_logs = []
    if log_path.exists():
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                existing_logs = json.load(f)
                if not isinstance(existing_logs, list):
                    existing_logs = [existing_logs]
        except Exception:
            existing_logs = []

    existing_logs.append(record)

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(existing_logs, f, indent=2)

    return entry_id

def get_recent_audit_logs(limit: int = 20) -> List[Dict[str, Any]]:
    """Retrieves recent audit log entries."""
    root = get_project_root()
    log_path = root / AUDIT_LOG_FILE
    if not log_path.exists():
        return []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            logs = json.load(f)
            if isinstance(logs, list):
                return logs[-limit:][::-1]
            return [logs]
    except Exception:
        return []
