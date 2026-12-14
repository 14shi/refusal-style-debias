"""Input of label_with_judges.py: a random 250 responses of each human-labelled set and all current-model responses."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "measurement"))
from common import load  # noqa: E402

human = load(with_wildguard=True).groupby("set").sample(n=250, random_state=0).sort_index()
new = pd.read_parquet(ROOT / "data" / "new_models" / "new_models.parquet")
rows = [{"uid": f"{tag}:{i}", "prompt": r.prompt, "response": r.response}
        for tag, frame in (("h", human), ("n", new)) for i, r in frame.iterrows()]
Path(__file__).with_name("judge_inputs.jsonl").write_text(
    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print(len(rows), "rows")
