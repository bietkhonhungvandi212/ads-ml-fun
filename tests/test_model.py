import numpy as np
import pandas as pd

from ads_ml import build_model, load, predict_proba, save, train_and_report


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "device": rng.choice(["mobile", "desktop"], n),
            "hour": rng.integers(0, 24, n),
            "bid": rng.uniform(0.1, 2.0, n),
        }
    )
    df["clicked"] = ((df["bid"] > 1.0) & (df["device"] == "mobile")).astype(int)
    return df


def test_train_predict_roundtrip(tmp_path):
    df = _data()
    preprocess = __import__("sklearn.compose", fromlist=["ColumnTransformer"]).ColumnTransformer(
        [("cat", __import__("sklearn.preprocessing", fromlist=["OneHotEncoder"]).OneHotEncoder(handle_unknown="ignore"), ["device"]),
         ("num", __import__("sklearn.preprocessing", fromlist=["StandardScaler"]).StandardScaler(), ["hour", "bid"])],
    )
    model = build_model(preprocess)
    report = train_and_report(model, df, df, target="clicked")
    assert report["valid"]["log_loss"] < 1
    path = tmp_path / "m.joblib"
    save(model, path)
    p = predict_proba(load(path), df.drop(columns=["clicked"]), target="clicked")
    assert len(p) == len(df) and p.between(0, 1).all()
