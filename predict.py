import joblib
import pandas as pd
from .config import Paths, Columns
from .data import build_text

class MLService:
    def __init__(self):
        self.paths = Paths()
        self.cols = Columns()
        self.queue = joblib.load(self.paths.models_dir / "queue_model.pkl")
        self.priority = joblib.load(self.paths.models_dir / "priority_model.pkl")

    def predict(self, subject, body):
        df = pd.DataFrame([{"subject": subject, "body": body}])
        text = build_text(df, self.cols)
        return {
            "queue": self.queue.predict(text)[0],
            "priority": self.priority.predict(text)[0]
        }
