from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

METRICS = ["p@1", "p@10", "mrr@10", "hit@10"]


def main(results_dir=Path("results")) -> None:
    rows = []
    for path in sorted(results_dir.glob("*/metrics.json")):
        if path.parent.name.startswith("suggest_"):
            continue
        m = json.loads(path.read_text())
        name = path.parent.name.rsplit("_", 2)[0]  # strip _YYYYMMDD_HHMMSS
        rows.append(
            {"retriever": name}
            | {k: m["all"][k] for k in METRICS}
            | {"novel p@1": m["novel"]["p@1"], "macro hit@10": m["macro_hit@10"]}
        )
    df = pd.DataFrame(rows).drop_duplicates("retriever", keep="last")
    print(df.sort_values("p@1").to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()