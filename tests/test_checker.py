import json
from pathlib import Path
import subprocess
import sys

import pytest

import checker
from evaluate import compare_case
from main import load_cases


@pytest.mark.parametrize("case", load_cases(), ids=lambda case: case["name"])
def test_extract_labeled_claims(case):
    assert checker.extract_claims(case["answer"]) == [item["claim"] for item in case["expected"]]


def test_bullets_greetings_and_independent_clauses():
    answer = (
        "Hello!\n- Refunds are automatic, and exchanges are free.\n"
        "2. Exchanges and repairs are free.\nThanks!"
    )
    assert checker.extract_claims(answer) == [
        "Refunds are automatic.", "Exchanges are free.", "Exchanges and repairs are free."
    ]


@pytest.mark.parametrize("answer", [
    "If a plan is active, exchanges are free, and refunds are automatic.",
    "Returns are free, and exchanges are available only for sealed items.",
    "Refunds are not automatic, and exchanges are never free.",
    "Members can exchange an item, and can request store credit.",
    "For enterprise customers refunds are automatic, and exchanges are free.",
])
def test_preserves_conditions_negation_and_shared_subjects(answer):
    assert checker.extract_claims(answer) == [answer]


@pytest.mark.parametrize(
    "labels, verdict, evidence, reason",
    [
        ([("entailment", .95), ("neutral", .90)], "supported", "First paragraph.", "entailed"),
        ([("neutral", .90), ("contradiction", .96)], "contradicted", "Second paragraph.", "contradicted"),
        ([("entailment", .65), ("neutral", .91)], "unsupported", None, "uncertain_inference"),
        ([("neutral", .51), ("neutral", .70)], "unsupported", None, "uncertain_inference"),
        ([("neutral", .93), ("neutral", .90)], "unsupported", None, "insufficient_evidence"),
        ([("entailment", .99), ("contradiction", .93)], "unsupported", None, "conflicting_evidence"),
        ([("entailment", .85), ("entailment", .96)], "supported", "Second paragraph.", "entailed"),
    ],
)
def test_pipeline_reasons_and_exact_evidence(monkeypatch, labels, verdict, evidence, reason):
    model = "cross-encoder/nli-deberta-v3-base"

    def score(passages, claim, selected_model, device):
        assert passages == ["First paragraph.", "Second paragraph."]
        assert claim == "Returns are free."
        assert selected_model == model
        assert device == "cpu"
        return ((passage, label, score) for passage, (label, score) in zip(passages, labels))

    monkeypatch.setattr(checker, "_score_passages", score)
    result = checker.check_grounding(
        "First paragraph.\r\n\r\nSecond paragraph.", "Returns are free.", model=model, device="cpu",
    )
    assert result == [{"claim": "Returns are free.", "verdict": verdict, "evidence": evidence, "reason": reason}]


def test_short_circuits_without_loading_model(monkeypatch):
    def unexpected(*args):
        pytest.fail("Empty inputs should not load PyTorch or the checkpoint")

    monkeypatch.setattr(checker, "_torch", unexpected)
    monkeypatch.setattr(checker, "_load_model", unexpected)
    assert checker.check_grounding("Returns are free.", "  ") == []
    result = checker.check_grounding("  ", "Returns are free.")
    assert result[0]["verdict"] == "unsupported"
    assert result[0]["evidence"] is None


def test_invalid_inputs():
    with pytest.raises(TypeError, match="must be strings"):
        checker.check_grounding(None, "")
    with pytest.raises(ValueError, match="model"):
        checker.check_grounding("", "", model="unknown")
    with pytest.raises(ValueError, match="device"):
        checker.check_grounding("", "", device="mps")


def test_retrieval_keeps_relevant_paragraph_and_its_condition():
    passages = [f"Catalog item {index} is available." for index in range(20)]
    policy = "Refunds cover damaged parcels.  This applies only within 7 days."
    passages.append(policy)
    candidates = checker._rank_passages("Refunds cover damaged parcels.", checker._passages("\n\n".join(passages)))
    assert len(candidates) == checker.MAX_PASSAGES
    assert candidates[0] == policy


def test_evaluation_alignment_tracks_missing_and_extra_claims():
    case = {
        "name": "alignment",
        "expected": [
            {"claim": "First.", "verdict": "supported"},
            {"claim": "Second.", "verdict": "unsupported"},
        ],
    }
    actual = [
        checker.ClaimResult(claim="Second.", verdict="unsupported", evidence=None, reason="uncertain_inference"),
        checker.ClaimResult(claim="Extra.", verdict="supported", evidence="Extra.", reason="entailed"),
    ]
    result = compare_case(case, actual)
    assert [row["actual"] for row in result["claims"]] == [None, "unsupported"]
    assert result["extra_claims"] == actual[1:]


def test_cli_json_and_missing_file(tmp_path):
    cli = Path(checker.__file__).with_name("main.py")
    reference = tmp_path / "reference.txt"
    answer = tmp_path / "answer.txt"
    reference.write_text("", encoding="utf-8")
    answer.write_text("Refunds are free.", encoding="utf-8")
    arguments = [sys.executable, str(cli), "--reference", str(reference), "--answer", str(answer), "--json"]
    completed = subprocess.run(arguments, capture_output=True, text=True, check=True)
    assert json.loads(completed.stdout)[0]["verdict"] == "unsupported"
    assert completed.stderr == ""
    arguments[-2] = str(tmp_path / "missing.txt")
    missing = subprocess.run(arguments, capture_output=True, text=True)
    assert missing.returncode == 1
    assert not missing.stdout
    assert "missing.txt" in missing.stderr
