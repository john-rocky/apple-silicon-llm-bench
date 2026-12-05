"""Generate the pinned TriviaQA question set → evaldata/triviaqa_test.jsonl.

Source: mandarjoshi/trivia_qa, config rc.nocontext, split validation (Apache 2.0).
rc.nocontext has no supporting passage, which is what closed-book recall means.

Deterministic: the first N usable rows of the split, in order. The file is part
of the protocol (like evaldata/gsm8k_test.jsonl); regenerate only to rebuild it
exactly, never to change it.

Each line: {"question": "...", "answers": ["alias", ...]}
Aliases of 1-2 characters are dropped: they match inside unrelated words and
would give credit to noise.

    pip install datasets
    python3 scripts/gen_triviaqa_evaldata.py          # 200 rows
"""
import json, sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "evaldata" / "triviaqa_test.jsonl"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    from datasets import load_dataset
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    written = 0
    with open(OUT, "w", encoding="utf-8") as fh:
        for row in ds:
            if written >= n:
                break
            ans = row.get("answer") or {}
            aliases = list(ans.get("normalized_aliases") or []) or list(ans.get("aliases") or [])
            value = ans.get("value") or ans.get("normalized_value")
            if value:
                aliases.append(value)
            aliases = sorted({a.strip() for a in aliases if a and len(a.strip()) > 2})
            q = (row.get("question") or "").strip()
            if not aliases or not q:
                continue
            fh.write(json.dumps({"question": q, "answers": aliases}, ensure_ascii=False) + "\n")
            written += 1
    print(f"wrote {written} questions -> {OUT}")


if __name__ == "__main__":
    main()
