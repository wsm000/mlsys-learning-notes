"""Record fingerprints and exact normalized-question overlap for the prepared splits."""
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "experiments" / "search-r1" / "datasets"
manifest={"source_commit":"4f801ceba56a3e82b22384a949b4d2f7ae302f36",
          "dataset_revision":"aa2da0496c1b1a50a66af7acabdf09c07a0cb79e","splits":{}}
questions={}
for split in ["train","dev","test"]:
    path=DATA / f"{split}.jsonl"
    blob=path.read_bytes()
    rows=[json.loads(line) for line in blob.decode("utf-8").split("\n") if line.strip()]
    questions[split]={" ".join(r["question"].lower().split()) for r in rows}
    manifest["splits"][split]={"count":len(rows),"sha256":hashlib.sha256(blob).hexdigest(),
                              "sources":dict(Counter(r["data_source"] for r in rows))}
manifest["exact_normalized_question_overlap"]={"train_dev":len(questions["train"] & questions["dev"]),
                                             "train_test":len(questions["train"] & questions["test"])}
manifest["overlap_limit"]="Exact lowercased whitespace-normalized string overlap only; not a semantic contamination audit."
manifest["package_versions"]={n:importlib.metadata.version(n) for n in ["pytrio","swanlab","transformers","datasets"]}
(ROOT / "data-manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
print(json.dumps(manifest,indent=2))
