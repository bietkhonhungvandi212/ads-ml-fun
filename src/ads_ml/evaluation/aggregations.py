"""CTR helpers for notebooks: take a DataFrame that is already loaded."""
import pandas as pd


def ctr_by(df: pd.DataFrame, cols, min_size: int = 1) -> pd.DataFrame:
    """Rows (size), clicks (sum), ctr and row share per group, biggest groups first.

    cols: a column name or a list of names (a list groups by the combination).
    min_size: drop groups with fewer rows; CTR on a handful of rows is noise.
    """
    cols = [cols] if isinstance(cols, str) else list(cols)
    clicks = df["click"].astype("int8")  # also works if click was loaded as str
    out = clicks.groupby([df[c] for c in cols]).agg(["size", "sum"])
    out["ctr"] = out["sum"] / out["size"]
    out["share"] = out["size"] / out["size"].sum()
    return out[out["size"] >= min_size].sort_values("size", ascending=False)


def ctr_by_many(df: pd.DataFrame, groupings, min_size: int = 1) -> dict:
    """{name: ctr_by(df, g)} for each grouping, e.g. ['banner_pos', ['site_id', 'banner_pos']]."""
    return {
        "+".join([g] if isinstance(g, str) else g): ctr_by(df, g, min_size) for g in groupings
    }
