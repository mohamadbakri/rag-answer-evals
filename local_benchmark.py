"""Run two prompt versions on the same four pages through local Ollama."""
import argparse
import json
from time import perf_counter

from evaluate import DATA, ROOT, post, read, score, write

PROMPTS = {
    "examples": (
        'Answer from the policies. Copy just the number or team name into answer. '
        'Write a source ID only in source. Examples for a different policy: '
        'S5: Parking costs 9 credits. Question: How many credits for parking? '
        'Response: {"answer":"9","source":"S5"}. Question: How much is fuel? '
        'Response: {"answer":"UNKNOWN","source":""}. '
        'If the policy does not address the precise question, use UNKNOWN and an empty source.'
    ),
    "baseline": "Use the policies to answer with a bare number or team name. Give the source ID or UNKNOWN if missing.",
    "strict": (
        "Find a sentence that explicitly answers the exact question, including its subject and qualifiers. "
        "Return a bare number or team name and its source ID. If a qualifier is missing or the "
        "policy only describes a similar item, set answer to UNKNOWN and source to an empty string."
    ),
}


def run(model, variant, cases, pages):
    refs = {f"S{i}": (name, page, text) for i, (name, page, text) in enumerate(
        ((name, n, t) for name, texts in pages.items() for n, t in enumerate(texts, 1)), 1)}
    context = "\n".join(f"{key}: {ref[2]}" for key, ref in refs.items())
    records = []
    for case in cases:
        payload = {
            "model": model, "stream": False, "options": {"temperature": 0, "seed": 42, "num_predict": 100},
            "format": {"type": "object", "properties": {"answer": {"type": "string"},
                       "source": {"type": "string"}}, "required": ["answer", "source"]},
            "messages": [{"role": "system", "content": PROMPTS[variant]},
                         {"role": "user", "content": context + "\nQuestion: " + case["question"]}],
        }
        start = perf_counter()
        response = post("http://127.0.0.1:11434/api/chat", json.dumps(payload).encode(), "application/json")
        result = json.loads(response["message"]["content"])
        key = result["source"].strip("[] ")
        citations = []
        if key:
            name, page, _ = refs.get(key, ("<unresolved>", None, None))
            citations.append({"document": name, "page": page})
        records.append({"id": case["id"], "answer": result["answer"], "citations": citations,
                        "source_id": key, "latency_ms": round((perf_counter() - start) * 1000),
                        "input_tokens": response.get("prompt_eval_count"),
                        "output_tokens": response.get("eval_count")})
        print(variant, case["id"], result, flush=True)
    return {"mode": "Ollama full context", "model": model, "variant": variant,
            "prompt": PROMPTS[variant], **score(cases, records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="llama3.2:latest")
    parser.add_argument("--variant", choices=list(PROMPTS))
    args = parser.parse_args()
    for variant in ([args.variant] if args.variant else PROMPTS):
        report = run(args.model, variant, read(DATA / "cases.json"), read(DATA / "pages.json"))
        write(ROOT / "build" / (variant + ".json"), report)
        print(report["metrics"])
