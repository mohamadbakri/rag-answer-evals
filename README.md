# RAG Answer Evals

Does a document assistant give the correct answer, point to the right page, and decline when the documents are silent? This Python benchmark evaluates those three behaviors separately. It pairs with the [Grounded Document Assistant API](https://github.com/mohamadbakri/document-assistant-api).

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
