"""
observability.py
================
Structured logging and run-level observability for the evaluation framework.

Every evaluation run emits JSONL (JSON Lines) log entries to a rotating file
so that individual runs can be replayed, debugged, or aggregated offline.

Each log entry is a JSON object with the envelope:
    {
        "ts"       : ISO-8601 UTC timestamp,
        "run_id"   : UUID of the current evaluation run,
        "event"    : event type string,
        "payload"  : event-specific dict
    }

Design rationale:
    Structured logging (vs plain-text) enables downstream analysis with tools
    like jq, Pandas, Elasticsearch, and cloud logging platforms.  The JSONL
    format is chosen for append-friendly, line-delimited streaming — the same
    approach used by OpenAI Evals and Weights & Biases artifact logging.
"""

import json
import logging
import logging.handlers
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CONSOLE_FORMAT = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s"
_DATE_FORMAT    = "%H:%M:%S"


def setup_logging(
    log_dir: str | Path = "logs",
    level: int = logging.INFO,
    run_id: str | None = None,
) -> logging.Logger:
    """
    Configure the root logger with:
        1. A coloured console handler (INFO+).
        2. A rotating plain-text file handler (DEBUG+).
        3. A JSONL structured-log file handler (all levels).

    Parameters
    ----------
    log_dir : Directory where log files are written.
    level   : Console log level (default INFO).
    run_id  : Optional run ID to embed in JSONL log entries.

    Returns
    -------
    logging.Logger  — root logger (pre-configured).
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Remove any handlers added by a previous call (useful in test suites).
    for h in root.handlers[:]:
        root.removeHandler(h)

    # --- Console handler ---
    console_h = logging.StreamHandler(sys.stdout)
    console_h.setLevel(level)
    console_h.setFormatter(logging.Formatter(_CONSOLE_FORMAT, datefmt=_DATE_FORMAT))
    root.addHandler(console_h)

    # --- Rotating plain-text file handler ---
    txt_path = log_dir / "eval_run.log"
    file_h = logging.handlers.RotatingFileHandler(
        txt_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_h.setLevel(logging.DEBUG)
    file_h.setFormatter(logging.Formatter(_CONSOLE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    root.addHandler(file_h)

    # --- JSONL structured handler ---
    jsonl_path = log_dir / "structured.jsonl"
    jsonl_h = _JsonlHandler(jsonl_path, run_id=run_id)
    jsonl_h.setLevel(logging.DEBUG)
    root.addHandler(jsonl_h)

    return root


class _JsonlHandler(logging.Handler):
    """
    Custom logging handler that writes structured JSON Lines entries.

    Each entry is a single JSON object followed by a newline, making the file
    directly parseable by `json.loads()` line by line.
    """

    def __init__(self, path: Path, run_id: str | None = None):
        super().__init__()
        self._path   = path
        self._run_id = run_id or "unknown"
        self._fh     = path.open("a", encoding="utf-8")

    def emit(self, record: logging.LogRecord):
        try:
            entry = {
                "ts":      datetime.now(timezone.utc).isoformat(),
                "run_id":  self._run_id,
                "level":   record.levelname,
                "logger":  record.name,
                "message": record.getMessage(),
            }
            if record.exc_info:
                import traceback
                entry["exception"] = traceback.format_exception(*record.exc_info)
            self._fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._fh.flush()
        except Exception:  # noqa: BLE001
            self.handleError(record)

    def close(self):
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass
        super().close()


class EvalLogger:
    """
    High-level structured event logger for the evaluation pipeline.

    Emits typed events that can be used for audit trails, dashboards,
    or offline metric recomputation.

    Parameters
    ----------
    run_id   : UUID of the current evaluation run.
    log_dir  : Directory where structured logs are written.
    """

    def __init__(self, run_id: str, log_dir: str | Path = "logs"):
        self._run_id  = run_id
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._path    = self._log_dir / f"run_{run_id[:8]}_events.jsonl"
        self._fh      = self._path.open("a", encoding="utf-8")
        self._logger  = logging.getLogger("EvalLogger")

    # ------------------------------------------------------------------ #
    # Typed event methods                                                  #
    # ------------------------------------------------------------------ #

    def log_run_start(self, agent_name: str, total_cases: int):
        self._emit("run_start", {"agent_name": agent_name, "total_cases": total_cases})

    def log_run_end(self, aggregate_metrics: dict):
        self._emit("run_end", {"aggregate_metrics": aggregate_metrics})

    def log_case_start(self, case_id: str, category: str):
        self._emit("case_start", {"case_id": case_id, "category": category})

    def log_case_result(
        self,
        case_id: str,
        agent_input: str,
        agent_output: str,
        rules_result_dict: dict,
        llm_result_dict: dict,
        metrics_dict: dict,
        latency_ms: float,
    ):
        self._emit("case_result", {
            "case_id":          case_id,
            "agent_input":      agent_input,
            "agent_output":     agent_output,
            "rules":            rules_result_dict,
            "llm_scores":       llm_result_dict,
            "metrics":          metrics_dict,
            "latency_ms":       round(latency_ms, 2),
        })

    def log_error(self, case_id: str, error: str):
        self._emit("case_error", {"case_id": case_id, "error": error})

    # ------------------------------------------------------------------ #
    # Internal                                                             #
    # ------------------------------------------------------------------ #

    def _emit(self, event: str, payload: dict[str, Any]):
        entry = {
            "ts":      datetime.now(timezone.utc).isoformat(),
            "run_id":  self._run_id,
            "event":   event,
            "payload": payload,
        }
        line = json.dumps(entry, ensure_ascii=False)
        self._fh.write(line + "\n")
        self._fh.flush()
        self._logger.debug("Event: %s | case=%s", event, payload.get("case_id", "—"))

    def close(self):
        self._fh.close()
        self._logger.info("EvalLogger closed. Structured events saved → %s", self._path)
