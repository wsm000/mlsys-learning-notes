"""Measure literal answer mentions as a weak diagnostic, not evidence sufficiency or faithfulness."""
import argparse
from collections import Counter
import json
from pathlib import Path
from protocol import parse_assistant
from reward import normalize_answer

def analyse(path):
    with Path(path).open(encoding="utf-8") as f:
        rows=[r for line in f if (r:=json.loads(line))["type"]=="trajectory"]
    assert len(rows)==70
    counts=Counter()
    cases={}
    for row in rows:
        observations=[m["content"] for m in row["messages"] if m["role"]=="tool"]
        queries=[p.query for text in row["assistant_texts"] if (p:=parse_assistant(text)).kind=="tool"]
        normalized_queries=[" ".join(q.lower().split()) for q in queries]
        duplicates=len(normalized_queries)-len(set(normalized_queries))
        if duplicates: counts["trajectories_with_exact_repeated_query"]+=1
        aliases=[(answer,normalize_answer(answer)) for answer in row["answers"] if normalize_answer(answer)]
        first_hit=None
        for index,text in enumerate(observations,1):
            if text.startswith("Search error:") or text=="Search returned no results.": continue
            evidence="\n".join(line for line in text.split("\n") if not line.strip().startswith(("URL:","Source:")))
            normalized=" "+normalize_answer(evidence)+" "
            for answer,alias in aliases:
                if " "+alias+" " in normalized:
                    first_hit={"search_index":index,"matched_reference":answer,"observation":text}
                    break
            if first_hit is not None: break
        mentioned=first_hit is not None
        outcome="correct" if row["exact_match"] else "incorrect"
        category=("answer_mentioned" if mentioned else "answer_not_mentioned")+"_"+outcome
        counts[category]+=1
        if mentioned and not row["valid_format"]: counts["answer_mentioned_but_invalid_format"]+=1
        if mentioned and not row["valid_format"] and first_hit["search_index"]<4:
            counts["answer_mentioned_before_cap_but_invalid_format"]+=1
        cases.setdefault(category,[])
        if len(cases[category])<2:
            cases[category].append({"id":row["id"],"question":row["question"],"references":row["answers"],
                "valid_format":row["valid_format"],"search_calls":row["search_calls"],
                "queries":queries,"final_text":row["final_text"],"first_literal_hit":first_hit})
    return {"input":str(path),"total_questions":len(rows),"counts":dict(counts),"cases":cases,
        "method":"Normalize using upstream answer normalization; exact token-boundary reference-alias substring in tool evidence, excluding Source and URL lines. Queries include emitted calls even when budget rejects execution.",
        "limitations":["Literal mention does not prove entailment, relevance, correctness, or use of evidence.",
                        "No mention does not prove evidence absence: aliases, paraphrases and multi-hop inference may suffice.",
                        "Common or short reference aliases can match incidentally; this is a triage proxy only."]}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    result=analyse(args.input)
    with Path(args.output).open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=True,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!="cases"},indent=2))
