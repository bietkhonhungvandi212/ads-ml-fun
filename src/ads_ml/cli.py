import argparse

import pandas as pd

from ads_ml.models.baseline_lr import load, predict_proba


def main() -> None:
    p = argparse.ArgumentParser(prog="ads-ml")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("csv")
    pr.add_argument("--model", default="models/ctr.joblib")
    pr.add_argument("--out", default="predictions.csv")
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    df.assign(ctr=predict_proba(load(a.model), df)).to_csv(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
