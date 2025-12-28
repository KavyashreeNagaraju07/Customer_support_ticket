from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Paths:
    project_root: Path = Path(__file__).resolve().parents[2]
    data_raw: Path = project_root / "data" / "raw" / "customer_support_tickets.csv"
    models_dir: Path = project_root / "models"
    reports_dir: Path = project_root / "reports"

@dataclass(frozen=True)
class Columns:
    text_subject: str = "subject"
    text_body: str = "body"
    target_queue: str = "queue"
    target_priority: str = "priority"
