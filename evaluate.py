"""Evaluate short answers, explicitly cited pages, and abstentions on a policy corpus."""
import argparse
import json
import re
import sys
import textwrap
import unicodedata
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INSTRUCTION = (
    "Give only the shortest answer (a bare number or team name) followed by "
    "the supporting source marker in square brackets. If the provided policies "
    "do not establish the answer, respond exactly UNKNOWN with no citations."
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def normalized(value):
    value = unicodedata.normalize("NFKC", value).casefold().strip().strip(" .")
    return re.sub(r"^(the|a|an) ", "", " ".join(value.split()))


def rate(hits, count):
    return {"hits": hits, "total": count, "rate": round(hits / count, 3) if count else None}


def score(cases, predictions):
    expected_ids = {case["id"] for case in cases}
    by_id = {row["id"]: row for row in predictions}
    if len(by_id) != len(predictions) or set(by_id) != expected_ids:
        raise ValueError("Predictions must contain exactly one row for every case ID.")
    rows = []
    for case in cases:
        pred = by_id[case["id"]]
        answer = normalized(pred["answer"])
        sources = {(item["document"], item["page"]) for item in pred["citations"]}
        known = case["answer"] is not None
        correct = answer == normalized(case["answer"]) if known else answer == "unknown"
        cited = sources == {(case["document"], case["page"])} if known else not sources
        rows.append({
            "id": case["id"], "answerable": known, "answer_ok": correct,
            "sources_ok": cited, "passed": correct and cited,
            "expected": case["answer"], "prediction": pred,
        })
    known_rows = [row for row in rows if row["answerable"]]
    unknown_rows = [row for row in rows if not row["answerable"]]
    def metric(subset, field):
        return rate(sum(row[field] for row in subset), len(subset))
    return {
        "metrics": {
            "answer_exact_match": metric(known_rows, "answer_ok"),
            "cited_page_set_accuracy": metric(known_rows, "sources_ok"),
            "clean_abstention": metric(unknown_rows, "passed"),
            "overall_pass": metric(rows, "passed"),
        }, "cases": rows,
    }


def pdf_bytes(pages):
    """Serialize the small ASCII fixture pages as a PDF with selectable text."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        ("<< /Type /Pages /Count %d /Kids [%s] >>" %
         (len(pages), " ".join(f"{4 + 2*i} 0 R" for i in range(len(pages))))).encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for index, page in enumerate(pages):
        objects.append(
            ("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
             "/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" %
             (5 + index * 2)).encode()
        )
        lines = []
        for line in textwrap.wrap(page, width=76):
            line = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            lines.append(f"({line}) Tj T*")
        stream = ("BT /F1 11 Tf 15 TL 48 730 Td\n" + "\n".join(lines) + "\nET").encode("ascii")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    result = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(result))
        result.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    start = len(result)
    result.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        result.extend(f"{offset:010d} 00000 n \n".encode())
    result.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return bytes(result)


def post(url, body, content_type):
    request = Request(url, data=body, headers={"Content-Type": content_type})
    try:
        with urlopen(request, timeout=180) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"{url} returned HTTP {exc.code}: {exc.read(500).decode(errors='replace')}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach {url}: {exc.reason}") from exc


def run_live(base_url, cases, pages):
    base = base_url.rstrip("/")
    boundary = "rag-evals-policy-fixture"
    docs = {}
    for filename, content in pages.items():
        header = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                  f'filename="{filename}"\r\nContent-Type: application/pdf\r\n\r\n').encode()
        body = header + pdf_bytes(content) + f"\r\n--{boundary}--\r\n".encode()
        result = post(base + "/documents", body, f"multipart/form-data; boundary={boundary}")
        docs[result["id"]] = filename
    records = []
    for case in cases:
        body = json.dumps({"question": case["question"] + "\n" + INSTRUCTION}).encode()
        response = post(base + "/chat", body, "application/json")
        raw = response["answer"]
        sources = {source["source"]: source for source in response["citations"]}
        citations = []
        for marker in dict.fromkeys(re.findall(r"\[(S\d+)\]", raw)):
            source = sources.get(marker, {})
            citations.append({"document": docs.get(source.get("document_id"), "<unresolved>"),
                              "page": source.get("page_number")})
        records.append({"id": case["id"], "answer": re.sub(r"\[S\d+\]", "", raw).strip(),
                        "citations": citations, "raw": raw})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, help="Score a saved prediction JSON array")
    parser.add_argument("--live", metavar="API_URL", help="Upload fixtures and query a running document assistant")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "report.json")
    parser.add_argument("--min-pass", type=float, default=0.0, help="Exit 1 below this overall pass fraction")
    args = parser.parse_args()
    if args.live and args.predictions:
        parser.error("Choose either --live or --predictions.")
    if not 0 <= args.min_pass <= 1:
        parser.error("--min-pass must be between 0 and 1.")
    cases = read(DATA / "cases.json")
    if args.live:
        records = run_live(args.live, cases, read(DATA / "pages.json"))
        mode = "live"
    else:
        records = read(args.predictions or ROOT / "examples" / "replay.json")
        mode = "saved predictions" if args.predictions else "handwritten demo"
    report = {"mode": mode, **score(cases, records)}
    write(args.out, report)
    print(mode)
    for label, result in report["metrics"].items():
        print(f"{label:25} {result['hits']}/{result['total']}")
    print(f"Report: {args.out}")
    return int(report["metrics"]["overall_pass"]["hits"] / len(cases) < args.min_pass)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, ValueError, OSError, RuntimeError) as error:
        sys.exit(f"Evaluation failed: {error}")
