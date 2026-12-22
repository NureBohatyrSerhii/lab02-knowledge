"""Перевірка обґрунтованості: чи ведуть усі посилання [[...]] на отримані джерела."""

import json
import re
import sys

CITATION = re.compile(r"\[\[([^\]]+)\]\]")
SOURCE = re.compile(r'source="\[\[([^\]]+)\]\]"')


def check_citations(answer: str, observations: list[str]) -> dict:
    cited = [c.split("|")[0].strip() for c in CITATION.findall(answer or "")]
    sources = {s.strip() for obs in observations for s in SOURCE.findall(obs or "")}
    titles = {s.split("#")[0].strip() for s in sources}
    valid = [c for c in cited if c in sources or c.split("#")[0].strip() in titles]
    return {
        "cited": len(cited),
        "valid": len(valid),
        "invalid": sorted(set(cited) - set(valid)),
        "grounded": bool(cited) and len(valid) == len(cited),
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Використання: uv run python -m eval.citations traces/trace_....json")
    data = json.loads(open(sys.argv[1], encoding="utf-8").read())
    observations = [r.get("observation") or "" for r in data["trace"]]
    print(json.dumps(check_citations(data["final_answer"], observations), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()