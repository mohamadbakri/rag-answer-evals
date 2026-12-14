# RAG Answer Evals

Does a document assistant give the correct answer, point to the right page, and decline when the documents are silent? This Python benchmark evaluates those three behaviors separately. It pairs with the [Grounded Document Assistant API](https://github.com/mohamadbakri/document-assistant-api).

## Local model experiment

I ran Llama 3.2 through Ollama (model ID a80c4f17acd5) with four fictional policy pages in context, temperature 0, seed 42, and the same 12 questions for each prompt. The model returned separate answer and source fields. This isolates answer generation from retrieval. Each link includes the prompt, per-case predictions, timing and token counts.

| Prompt | Correct short answer | Correct source | Clean abstention | Overall |
| --- | --- | --- | --- | --- |
| [Baseline](results/baseline.json) | 1/8 | 7/8 | 0/4 | 1/12 |
| [Strict instructions](results/strict.json) | 0/8 | 6/8 | 3/4 | 3/12 |
| [Worked examples](results/examples.json) | 7/8 | 8/8 | 2/4 | 9/12 |

The examples demonstrated which value belongs in each JSON field. The baseline frequently copied a source ID into the answer. The strict prompt improved abstention but introduced extra formatting such as braces around numbers. Even with examples, T3 returned S2 instead of the travel desk, U2 guessed a substitute approver, and U3 applied a rail refund deadline to bus tickets. Exact match penalizes formatting as well as factual errors. These results cover one run per prompt on a small development set used during prompt iteration.

With Ollama serving llama3.2:latest locally, run all variants or just one:

    python local_benchmark.py
    python local_benchmark.py --variant examples

New reports go into build/. To check the saved scores without a model, run python -m unittest.

## Reproduce the offline demo

With Python 3.9 or newer, clone this repository and run the command below from its root. The replay uses Python's standard library and makes no network requests.

    python evaluate.py

Open `build/report.json` for the expected answer, prediction, source pages and verdict for each case. The [committed report](examples/demo-report.json) uses 12 **handwritten example predictions**. These numbers illustrate the scoring rules. They do not measure a deployed model.

| Metric | Demo result | Scoring rule |
| --- | --- | --- |
| Short answer exact match | 7/8 | On answerable questions, compare after normalizing case, whitespace, terminal periods and leading articles. |
| Cited page set accuracy | 6/8 | On answerable questions, the cited document and page set must match the labeled set exactly. |
| Clean abstention | 2/4 | On unanswerable questions, require `UNKNOWN` and an empty citation list. |
| Overall pass | 7/12 | Both the answer and the citations must pass for the case. |

**Why score the page?** In case T4 the assistant says a rail refund takes 48 hours. That number also appears in the laptop policy. The replay cites the laptop page, so it earns answer credit and fails the case. In U3 the question asks about bus tickets. The policy only covers rail, so the expected response is `UNKNOWN`.

## Evaluate a running assistant

Start the linked API in a dedicated local instance with an empty database and its provider credentials configured. Then run:

    python evaluate.py --live http://localhost:8000 --out build/live.json

The runner generates two small text PDFs from [four fictional policy pages](data/pages.json), uploads them through `/documents`, and sends the 12 [labeled questions](data/cases.json) to `/chat`. This uses the API's configured model and embeddings and leaves the two documents indexed. Only source markers explicitly used in the answer count. An unrecognized marker fails the citation check.

## Compare runs

To score your own predictions, follow the format in [examples/replay.json](examples/replay.json). Include exactly one entry per case ID. To use an 80% threshold in a pipeline:

    python evaluate.py --predictions my-predictions.json --out build/candidate.json --min-pass 0.80

A completed run writes its report and returns exit code 1 if the pass fraction is below the threshold. For a prompt experiment, keep the policy pages and cases fixed, record the model ID and prompt revision, and compare which case IDs changed. CI replays the handwritten fixture and checks that the generated report still matches the committed report.

## Interpretation

This is a small, fixed benchmark for short answers. A correct paraphrase can fail exact match. Citing the labeled page checks source selection, not whether every sentence follows from that page. Four unanswerable questions probe abstention. A larger held-out set and human review would be needed to estimate general accuracy.
