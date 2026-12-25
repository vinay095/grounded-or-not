"""Evaluate both supported checkpoints against the same independently labeled cases."""

import argparse
from collections import defaultdict, deque
import json
from time import perf_counter

from checker import ClaimResult, MODEL_REVISIONS, _load_model, _resolve_device, check_grounding
from main import add_model_arguments, load_cases


def _claim_key(claim: str) -> str:
    return " ".join(claim.split()).rstrip(".!?").casefold()


def compare_case(case: dict, actual: list[ClaimResult]) -> dict:
    """Align by claim text so a missing claim cannot shift subsequent verdicts."""
    by_claim = defaultdict(deque)
    for index, result in enumerate(actual):
        by_claim[_claim_key(result["claim"])].append(index)
    matched_indices = set()
    rows = []
    for expected in case["expected"]:
        matches = by_claim[_claim_key(expected["claim"])]
        result = None
        if matches:
            index = matches.popleft()
            matched_indices.add(index)
            result = actual[index]
        rows.append({
            "claim": expected["claim"],
            "expected": expected["verdict"],
            "actual": result["verdict"] if result else None,
            "reason": result["reason"] if result else "missing_claim",
            "evidence": result["evidence"] if result else None,
        })
    extra = [result for index, result in enumerate(actual) if index not in matched_indices]
    return {"name": case["name"], "claims": rows, "extra_claims": extra}


def evaluate(model: str, device: str) -> dict:
    cases = load_cases()
    selected_device = _resolve_device(device)
    _load_model(model, selected_device)
    # Warm up one representative pair before timing the full checker passes.
    first = cases[0]
    check_grounding(first["reference"], first["answer"], model=model, device=selected_device)
    case_results = []
    elapsed = 0.0
    for case in cases:
        start = perf_counter()
        actual = check_grounding(case["reference"], case["answer"], model=model, device=selected_device)
        elapsed += perf_counter() - start
        case_results.append(compare_case(case, actual))

    rows = [row for case in case_results for row in case["claims"]]
    correct = sum(row["actual"] == row["expected"] for row in rows)
    missing = sum(row["actual"] is None for row in rows)
    extras = [item for case in case_results for item in case["extra_claims"]]
    false_supported = [
        {"case": case["name"], **row}
        for case in case_results
        for row in case["claims"]
        if row["actual"] == "supported" and row["expected"] != "supported"
    ]
    return {
        "model": model,
        "revision": MODEL_REVISIONS[model],
        "device": selected_device,
        "cases_evaluated": len(cases),
        "claims_evaluated": len(rows),
        "correct_verdicts": correct,
        "incorrect_verdicts": len(rows) - correct - missing,
        "overall_accuracy": correct / len(rows) if rows else None,
        "false_supported_count": len(false_supported),
        "false_supported": false_supported,
        "unmatched_supported_count": sum(item["verdict"] == "supported" for item in extras),
        "claim_extraction_failures": {"missing_claims": missing, "extra_claims": len(extras)},
        "inference_seconds": round(elapsed, 4),
        "cases": case_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the checker against its policy examples.")
    add_model_arguments(parser)
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.model, args.device), indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
