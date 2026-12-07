"""Exercise actual evaluation validation against missing completion, corruption and stale summaries."""
import hashlib
import json
from pathlib import Path
import tempfile
from analyse_evaluation import load

root=Path(__file__).resolve().parent
source=root / "eval-base-wikipedia-70.jsonl"
manifest=json.loads(source.with_name(source.stem+"-manifest.json").read_text(encoding="utf-8"))
original=source.read_bytes()
passed=[]
with tempfile.TemporaryDirectory(prefix="search-r1-integrity-") as temp:
    path=Path(temp)/"evaluation.jsonl"
    manifest_path=path.with_name(path.stem+"-manifest.json")
    def write_data(blob,meta):
        path.write_bytes(blob)
        manifest_path.write_text(json.dumps(meta),encoding="utf-8")
    def rejects(label):
        try:
            load(path)
        except AssertionError:
            passed.append(label)
        else:
            raise AssertionError(f"Validator accepted {label}")
    write_data(original,manifest)
    assert len(load(path)[0])==70
    passed.append("unaltered complete evaluation accepted")
    write_data(original,{**manifest,"completed":False})
    rejects("incomplete manifest rejected")
    write_data(original+b"\n",manifest)
    rejects("changed bytes rejected")
    records=[json.loads(line) for line in original.decode("utf-8").split("\n") if line.strip()]
    for row in records:
        if row["type"]=="summary": row["metrics"]["em/macro"]=0.99
    altered=("\n".join(json.dumps(row) for row in records)+"\n").encode("utf-8")
    write_data(altered,{**manifest,"output_sha256":hashlib.sha256(altered).hexdigest()})
    rejects("internally inconsistent summary rejected even with matching hash")
print(json.dumps({"passed":passed},indent=2))
