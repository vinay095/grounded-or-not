import os

import pytest

from checker import DEFAULT_MODEL, check_grounding
from main import load_cases

pytestmark = pytest.mark.integration
MODEL = os.environ.get("GROUNDING_TEST_MODEL", DEFAULT_MODEL)
DEVICE = os.environ.get("GROUNDING_TEST_DEVICE", "auto")
CASES = {case["name"]: case for case in load_cases()}
DEMO = [case for case in CASES.values() if case["demo"]]


@pytest.mark.parametrize("case", DEMO, ids=lambda case: case["name"])
def test_demo_cases_with_real_model(case):
    results = check_grounding(case["reference"], case["answer"], model=MODEL, device=DEVICE)
    actual = [{"claim": item["claim"], "verdict": item["verdict"]} for item in results]
    assert actual == case["expected"]
    for item in results:
        if item["verdict"] == "supported":
            assert item["evidence"] and item["evidence"] in case["reference"]
        else:
            assert item["evidence"] is None


def test_explicit_contradiction_with_real_model():
    case = CASES["Negation — prepaid labels"]
    (result,) = check_grounding(case["reference"], case["answer"], model=MODEL, device=DEVICE)
    assert result["verdict"] == case["expected"][0]["verdict"]
    assert result["evidence"] == case["reference"]


def test_conditional_policy_with_real_model():
    case = CASES["Preserved condition — rescheduling"]
    (result,) = check_grounding(case["reference"], case["answer"], model=MODEL, device=DEVICE)
    assert result["verdict"] == case["expected"][0]["verdict"]
    assert result["evidence"] == case["reference"]
