"""Validate complete evaluations and produce descriptive paired comparisons."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

def load(path):
    path=Path(path)
    manifest=json.loads(path.with_name(path.stem+"-manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("completed") is True, "Evaluation manifest is incomplete"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest["output_sha256"], "Result hash mismatch"
    with path.open(encoding="utf-8") as f:
        records=[json.loads(line) for line in f if line.strip()]
    rows=[r for r in records if r["type"]=="trajectory"]
    summaries=[r for r in records if r["type"]=="summary"]
    assert len(rows)==70 and len(summaries)==1, "Expected 70 trajectories and one summary"
    assert len({r["id"] for r in rows})==70, "Duplicate question IDs"
    sources=Counter(r["data_source"] for r in rows)
    assert len(sources)==7 and set(sources.values())=={10}, sources
    for r in rows:
        assert r["reward"]==(float(r["exact_match"]) if r["valid_format"] else -0.1)
    metrics=summaries[0]["metrics"]
    expected={"em/macro":sum(r["exact_match"] for r in rows)/len(rows),
              "format/rate":sum(r["valid_format"] for r in rows)/len(rows),
              "rollout/search_calls":sum(r["search_calls"] for r in rows)/len(rows),
              "rollout/no_search_rate":sum(r["search_calls"]==0 for r in rows)/len(rows)}
    for source in sources:
        group=[r for r in rows if r["data_source"]==source]
        expected[f"em/{source}"]=sum(r["exact_match"] for r in group)/len(group)
    for key,value in expected.items():
        assert math.isclose(metrics[key],value,rel_tol=1e-12,abs_tol=1e-12), f"Summary mismatch: {key}"
    assert summaries[0]["evaluated_examples"]==len(rows)
    return rows,summaries[0]

def describe(rows,summary):
    tools=[m for r in rows for m in r["messages"] if m["role"]=="tool"]
    counts={"correct":sum(r["exact_match"] for r in rows),
            "valid_format":sum(r["valid_format"] for r in rows),
            "invalid_format":sum(not r["valid_format"] for r in rows),
            "invalid_at_search_cap":sum(not r["valid_format"] and r["search_calls"]==4 for r in rows),
            "correct_with_no_search":sum(r["exact_match"] and r["search_calls"]==0 for r in rows),
            "final_tool_call":sum("<tool_call>" in r["final_text"] for r in rows),
            "tool_observations":len(tools),
            "empty_tool_observations":sum(m["content"]=="Search returned no results." for m in tools),
            "error_tool_observations":sum(m["content"].startswith("Search error:") for m in tools)}
    by_source={}
    for source in sorted({r["data_source"] for r in rows}):
        group=[r for r in rows if r["data_source"]==source]
        by_source[source]={"total":len(group),"correct":sum(r["exact_match"] for r in group),
                           "format_valid":sum(r["valid_format"] for r in group)}
    return {"counts":counts,"by_source":by_source,"metrics":summary["metrics"]}

def compare(base,checkpoint,base_path,checkpoint_path):
    paths=[Path(p).with_name(Path(p).stem+"-manifest.json") for p in [base_path,checkpoint_path]]
    manifests=[json.loads(p.read_text(encoding="utf-8")) for p in paths]
    for key in ["data_sha256","source_commit","source_sha256","packages","python"]:
        assert manifests[0][key]==manifests[1][key], f"Manifest mismatch: {key}"
    for key,value in manifests[0]["args"].items():
        if key not in {"model_path","output"}:
            assert value==manifests[1]["args"][key], f"Argument mismatch: {key}"
    assert [r["id"] for r in base]==[r["id"] for r in checkpoint], "Question order changed"
    regressions=[]
    improvements=[]
    for a,b in zip(base,checkpoint,strict=True):
        assert (a["question"],a["answers"],a["data_source"])==(b["question"],b["answers"],b["data_source"])
        if a["exact_match"] and not b["exact_match"]: regressions.append(a["id"])
        if not a["exact_match"] and b["exact_match"]: improvements.append(a["id"])
    n=len(improvements)+len(regressions)
    p=min(1.0,2*sum(math.comb(n,k) for k in range(min(len(improvements),len(regressions))+1))/(2**n)) if n else 1.0
    return {"improved_ids":improvements,"regressed_ids":regressions,
            "net_correct_change":len(improvements)-len(regressions),"mcnemar_exact_two_sided_p":p,
            "limitation":"Single run, 70 dev questions and changing online evidence; no stable generalization conclusion."}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    output=Path(args.output)
    if output.exists(): raise FileExistsError(output)
    base,base_summary=load(args.base)
    result={"base":describe(base,base_summary)}
    if args.checkpoint:
        checkpoint,checkpoint_summary=load(args.checkpoint)
        result["checkpoint"]=describe(checkpoint,checkpoint_summary)
        result["paired_comparison"]=compare(base,checkpoint,args.base,args.checkpoint)
    output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
