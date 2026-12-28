"""Helpers for the Markdown reports."""

import numpy as np
import pandas as pd


def md(df: pd.DataFrame, digits: int = 2) -> str:
    """Format a table as Markdown."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return ("yes" if v else "no") if isinstance(v, (bool, np.bool_)) else str(v)
    lines = [list(df.columns), ["---"] * df.shape[1], *(map(cell, r) for r in df.itertuples(index=False))]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)
