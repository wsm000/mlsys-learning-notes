"""Check scoring, one public Wikipedia query, and PyTrio capabilities."""
import dataclasses
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments" / "search-r1"))
from reward import score_answer
from search import create_search_client


def scoring_probe():
    cases = [
        ("Answer: France", 1.0),
        ("Answer: the FRANCE!", 1.0),
        ("Answer: United Kingdom", 0.0),
        ("France", -0.1),
        ("Answer:", -0.1),
        ("Answer: France\nAnswer: France", -0.1),
        ("Reasoning text\nAnswer: France", 1.0),
    ]
    results = []
    for text, expected in cases:
        actual = dataclasses.asdict(score_answer(text, ["France"]))
        results.append({"text": text, "expected_reward": expected, **actual})
        assert actual["reward"] == expected, results[-1]
    return {"passed": len(results), "cases": results}


def search_probe():
    client = create_search_client("wikipedia", timeout=8.0)
    client.max_retries = 0
    result = client.search("Antoine de Saint-Exupery birthplace")
    return {"backend": "wikipedia", "result": dataclasses.asdict(result),
            "requests": client.stats.requests, "metrics": client.stats.metrics()}


def service_probe():
    try:
        import pytrio
        client = pytrio.ServiceClient()
        result = client.get_server_capabilities()
        if hasattr(result, "model_dump"):
            result = result.model_dump(mode="json")
        elif dataclasses.is_dataclass(result):
            result = dataclasses.asdict(result)
        return {"ok": True, "capabilities": result}
    except Exception as exc:
        return {"ok": False, "error_type": type(exc).__name__,
                "status_code": getattr(exc, "status_code", None)}


if __name__ == "__main__":
    result = {"scoring": scoring_probe()}
    with ThreadPoolExecutor(max_workers=2) as pool:
        sf = pool.submit(search_probe)
        pf = pool.submit(service_probe)
        result["search"] = sf.result()
        result["pytrio"] = pf.result()
    output = ROOT / "preflight-result.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
