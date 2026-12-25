"""Command-line entry point for the policy grounding checker."""

import argparse
import json
from pathlib import Path

from checker import DEFAULT_MODEL, DEVICES, MODEL_REVISIONS, check_grounding


def load_cases() -> list[dict]:
    return json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--model", choices=MODEL_REVISIONS, default=DEFAULT_MODEL)


def _read_text(path: Path) -> str:
    # Preserve line endings for evidence quotations.
    return path.read_bytes().decode("utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify answer claims against a support policy.",
        epilog="The first model run downloads weights from Hugging Face.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--reference", type=Path, metavar="FILE")
    mode.add_argument("--reference-text", metavar="TEXT")
    answer = parser.add_mutually_exclusive_group()
    answer.add_argument("--answer", type=Path, metavar="FILE")
    answer.add_argument("--answer-text", metavar="TEXT")
    parser.add_argument("--json", action="store_true", help="Write JSON to stdout.")
    add_model_arguments(parser)
    args = parser.parse_args()

    has_answer = args.answer is not None or args.answer_text is not None
    if args.demo == has_answer:
        parser.error("Use --demo by itself or pair a reference input with an answer input.")
    try:
        if args.demo:
            cases = [case for case in load_cases() if case["demo"]]
        else:
            reference = _read_text(args.reference) if args.reference else args.reference_text
            answer_text = _read_text(args.answer) if args.answer else args.answer_text
            cases = [{"name": "", "reference": reference, "answer": answer_text}]
        results = [
            {
                "name": case["name"],
                "claims": check_grounding(
                    case["reference"], case["answer"], device=args.device, model=args.model
                ),
            }
            for case in cases
        ]
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")

    if args.json:
        print(json.dumps(results if args.demo else results[0]["claims"], indent=2))
        return
    for result in results:
        if result["name"]:
            print(result["name"])
        if not result["claims"]:
            print("No factual claims extracted.")
        for item in result["claims"]:
            print(f"  {item['verdict'].upper()} ({item['reason']}) | {item['claim']}")
            if item["evidence"] is not None:
                print(f"    Evidence: {item['evidence']}")


if __name__ == "__main__":
    main()
