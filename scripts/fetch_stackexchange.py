"""Pull question titles out of the Stack Exchange dumps (run once; needs data/raw/<site>/dump.7z)."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import py7zr

RAW = Path(__file__).parent.parent / "data/raw"


def titles(site: str) -> pd.DataFrame:
    folder = RAW / site
    posts = folder / "Posts.xml"
    if not posts.exists():
        with py7zr.SevenZipFile(folder / "dump.7z") as z:
            z.extract(path=folder, targets=["Posts.xml"])
    rows = []
    for _, el in ET.iterparse(posts):
        if el.tag == "row" and el.get("PostTypeId") == "1":
            rows.append({"post_id": int(el.get("Id")), "title": el.get("Title"), "score": int(el.get("Score")),
                         "tags": el.get("Tags"), "closed": el.get("ClosedDate") is not None})
        el.clear()
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for site in sys.argv[1:] or ["security", "reverseengineering"]:
        df = titles(site)
        df.to_parquet(RAW / f"{site}.parquet")
        print(site, len(df), "questions, median title words", df.title.str.split().str.len().median())
