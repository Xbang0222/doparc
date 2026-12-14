"""汇总山谷校准结果（scripts/calib_band.py 的输出）：真值落在山谷里的比例，按航迹是否接近直线分组。

用法：python3 scripts/calib_report.py calib/e11.csv calib/e12.csv
"""

import argparse

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    df = pd.concat([pd.read_csv(f) for f in args.files], ignore_index=True)
    print("events", len(df))
    q = [0.5, 0.8, 0.9, 0.95, 0.99]
    groups = [("all", df), ("model_rms<=0.5", df[df.model_rms <= 0.5]), ("model_rms<=0.2", df[df.model_rms <= 0.2])]
    for name, sub in groups:
        print(f"\n== {name}: n={len(sub)}")
        print("excess q:", np.round(sub.excess.quantile(q).values, 3),
              " rms_min q:", np.round(sub.rms_min.quantile(q).values, 3))
        s = pd.Series({c[3:]: sub[c].mean() for c in df if c.startswith("in_")})
        s.index = pd.MultiIndex.from_tuples([tuple(i.split("_")) for i in s.index], names=["tol", "floor"])
        print("coverage (truth inside band):")
        print(s.unstack().round(3).to_string())


if __name__ == "__main__":
    main()
