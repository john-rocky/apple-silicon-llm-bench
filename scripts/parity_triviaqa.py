"""TriviaQA quality harness: closed-book factual recall, one score per build.

Follows the protocol of scripts/parity_gsm8k.py so the two tasks can be reported
side by side: chat template applied, thinking OFF unless --thinking, greedy, one
extractor and one scorer for every arm, and a pinned question set.

Why a second task: one quality number hides where quantization damage lands.
quantcost (github.com/Ani-2003-HD/quantcost) measured Qwen2.5-1.5B under
llama.cpp breaking on GSM8K at Q3 but on TriviaQA only at Q2. Reasoning and
recall degrade at different bit-widths, so they are reported separately.

The pinned evaldata/triviaqa_test.jsonl is part of the protocol: n=100 means
the FIRST 100 rows of this exact file. Do not substitute question sets.
Regenerate it only with scripts/gen_triviaqa_evaldata.py.

Scoring: normalised containment. The model's answer (first 400 characters) is
lowercased, stripped of punctuation and articles, and checked for any of the
question's answer aliases. Containment rather than equality because small
instruct models add a few words even when told not to. The prompt asks for the
bare answer and generation is capped at 48 tokens, which limits how much a
ramble can pick up a correct alias by accident.

Matching is on whole words, so the alias "ten" is not found inside "tennis".

Aliases that already appear in the question are ignored for that question. Some
TriviaQA alias lists include the question's own wording ("Who was the Georgia
Peach?" lists "georgia peach"), and small models often restate the question, so
without this an echo of the question scores as correct. 3 of the first 100 rows
have such an alias.
Either/or questions are the exception, since their answer is one of the options
the question names.

Arms:
  --which mlx : pip mlx_lm (Apple Silicon Mac)
Other arms follow the pattern of parity_gsm8k.py and are not added yet.

Reports land in results/quality/ (TRIVIAQA_REPORTS to override).

    python scripts/parity_triviaqa.py --which mlx \\
        --mlx-path mlx-community/Qwen2.5-0.5B-Instruct-4bit --n 100
"""
import argparse, json, os, re, string, time, unicodedata
from pathlib import Path

DATA = os.environ.get("TRIVIAQA_DATA", str(
    Path(__file__).resolve().parent.parent / "evaldata" / "triviaqa_test.jsonl"))

INSTRUCTION = ("Answer the question with the shortest possible factual answer. "
               "Give only the answer itself, no sentence and no explanation.\n\n")

MAX_CHARS = 400  # only the start of the answer is scored


def load_q(n):
    """First n rows of the pinned file: (question, [answer aliases])."""
    out = []
    for line in open(DATA, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        out.append((d["question"], d["answers"]))
        if len(out) >= n:
            break
    return out


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize(s):
    """SQuAD-style: lowercase, drop punctuation and articles, squeeze spaces."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s).lower().translate(_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def _has(phrase, text):
    """Whole-word containment on normalised text: "ten" is not found in "tennis"."""
    return bool(phrase) and f" {phrase} " in f" {text} "


def match(text, aliases, question=""):
    """Return the first alias found in the answer, or None.

    Aliases that appear in the question are skipped, so restating the question
    does not score as an answer. Either/or questions ("Who was born first, X or
    Y?") are the exception: there the answer is one of the options it names.
    """
    t = normalize((text or "")[:MAX_CHARS])
    nq = normalize(question)
    either_or = _has("or", nq)
    for a in aliases:
        na = normalize(a)
        if not either_or and _has(na, nq):
            continue
        if _has(na, t):
            return a
    return None


def run_mlx(qs, mlx_path, max_tokens, thinking=False):
    from mlx_lm import load, generate
    import mlx.core as mx
    model, tok = load(mlx_path)
    c = 0
    for i, (q, aliases) in enumerate(qs):
        # Same matched-mode rule as parity_gsm8k.py: thinking OFF unless --thinking.
        msg = [{"role": "user", "content": INSTRUCTION + "Question: " + q}]
        try:
            prompt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=thinking)
        except TypeError:
            prompt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        try:
            txt = generate(model, tok, prompt=prompt, max_tokens=max_tokens, verbose=False)
        except Exception as e:
            print(f"  mlx {i+1}/{len(qs)} ERR {type(e).__name__}: {str(e)[:60]}", flush=True)
            txt = ""
        try:
            mx.clear_cache()
        except Exception:
            pass
        hit = match(txt, aliases, q)
        c += hit is not None
        shown = " ".join(txt.split())[:60]
        print(f"  mlx {i+1}/{len(qs)} {'OK' if hit else '..'} out={shown!r}", flush=True)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--which", choices=["mlx"], required=True)
    ap.add_argument("--mlx-path", required=True)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--thinking", action="store_true",
                    help="thinking ON (then it must be ON for every arm compared)")
    ap.add_argument("--tag", default=None, help="label for the result json")
    args = ap.parse_args()

    qs = load_q(args.n)
    t = time.time()
    c = run_mlx(qs, args.mlx_path, args.max_tokens, thinking=args.thinking)
    tag = args.tag or "mlx"
    acc = c / len(qs)
    print(f"== {tag}: {c}/{len(qs)} = {100*acc:.1f}%   ({time.time()-t:.0f}s)")

    report = {
        "schemaVersion": 1,
        "tag": tag, "n": len(qs), "correct": c, "acc": acc, "max_tokens": args.max_tokens,
        "runtime": "mlx-swift",  # same label parity_gsm8k.py uses for its mlx arm
        "task": "triviaqa",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {
            "id": os.environ.get("TRIVIAQA_MODEL_ID") or args.mlx_path,
            "quantization": os.environ.get("TRIVIAQA_QUANT", "unrecorded (set TRIVIAQA_QUANT)"),
        },
        "conditions": {"maxOutputTokens": args.max_tokens, "thinking": bool(args.thinking)},
        "metrics": {"triviaqaAccuracy": acc, "triviaqaN": len(qs)},
    }
    outdir = os.environ.get("TRIVIAQA_REPORTS", "results/quality")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"triviaqa_{tag}.json")
    json.dump(report, open(path, "w"), indent=2)
    print(f"   wrote {path}")


if __name__ == "__main__":
    main()
