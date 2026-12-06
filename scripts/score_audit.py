"""Compare Shankara's 200 blind labels with the datasets' labels. Writes results/audit_summary.csv."""
import pandas as pd

from common import DATA, RESULTS

mine = pd.read_csv(RESULTS / "label-audit.csv").merge(pd.read_parquet(DATA / "audit_key.parquet"), on="n", suffixes=("_hand", "_data"))
mine["given"] = mine.label_data.map({1: "attack", 0: "benign"})
mine["verdict"] = "disagree"
mine.loc[mine.label_hand == mine.given, "verdict"] = "agree"
mine.loc[mine.label_hand == "unsure", "verdict"] = "unsure"
table = mine.pivot_table(index=["given", "source"], columns="verdict", values="n", aggfunc="count", fill_value=0, margins=True)
table.to_csv(RESULTS / "audit_summary.csv")

if __name__ == "__main__":
    print(table)
    d = mine[mine.label_hand != "unsure"]
    print("agreement, leaving out unsure:", round((d.label_hand == d.given).mean(), 3), "of", len(d))
