import pandas as pd
from .config import Columns

def build_text(df: pd.DataFrame, cols: Columns) -> pd.Series:
    subject = df[cols.text_subject].fillna("")
    body = df[cols.text_body].fillna("")
    return (subject + "\n\n" + body).str.strip()
