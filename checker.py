"""Check whether an English support-policy reference grounds each answer claim."""

import math
import re
from collections import Counter
from collections.abc import Iterator
from functools import lru_cache
from typing import TypedDict

DEFAULT_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
MODEL_REVISIONS = {
    DEFAULT_MODEL: "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
    "cross-encoder/nli-deberta-v3-base": "6c749ce3425cd33b46d187e45b92bbf96ee12ec7",
}
DEVICES = ("auto", "cpu", "cuda")
NLI_LABELS = {0: "contradiction", 1: "entailment", 2: "neutral"}
DECISIVE_SCORE = 0.80
MAX_PASSAGES = 12
BATCH_SIZE = 4

_SENTENCE_BREAK = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“])')
_BULLET = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
_FILLER = re.compile(
    r"(?:hi|hello|hey|thanks|thank you|you're welcome|you’re welcome|"
    r"happy to help|of course|sure|let me know if you have any questions)[.!?, ]*",
    re.IGNORECASE,
)
_GREETING = re.compile(r"^(?:hi|hello|hey|sure|of course)[!,]\s+", re.IGNORECASE)
# Split one common list-like construction whose clauses each have a subject and verb.
_COORDINATOR = re.compile(r",\s+and\s+", re.IGNORECASE)
_POLICY_CLAUSE = re.compile(
    r"[\w]+(?:[ -][\w]+){0,5}\s+(?:can|may|must|is|are|will|has|have)\s+\S",
    re.IGNORECASE,
)
_SHARED_SCOPE = re.compile(
    r"\b(?:if|unless|except|only|provided|when|while|where|before|after|once|"
    r"although|because|until|subject to|as long as|so long as|in case|"
    r"for|with|during|without|not|no|never|neither|both|but|or)\b|[;:()]",
    re.IGNORECASE,
)


class ClaimResult(TypedDict):
    claim: str
    verdict: str
    evidence: str | None
    reason: str


def extract_claims(answer: str) -> list[str]:
    """Extract sentences and split a narrow set of independent coordinated clauses."""
    claims = []
    for line in answer.splitlines():
        line = _BULLET.sub("", line.strip())
        for sentence in _SENTENCE_BREAK.split(line):
            sentence = _GREETING.sub("", sentence).strip()
            if not sentence or _FILLER.fullmatch(sentence) or sentence.endswith("?"):
                continue
            parts = _COORDINATOR.split(sentence)
            if (
                len(parts) == 2
                and "," not in "".join(parts)
                and not _SHARED_SCOPE.search(sentence)
                and _POLICY_CLAUSE.match(parts[0])
                and _POLICY_CLAUSE.match(parts[1])
            ):
                first, second = parts
                claims.extend([first + ".", second[0].upper() + second[1:]])
            else:
                claims.append(sentence)
    return claims


def _passages(reference: str) -> list[str]:
    passages = []
    for paragraph in re.split(r"\r?\n[ \t]*\r?\n", reference.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        boundaries = list(_SENTENCE_BREAK.finditer(paragraph))
        if len(boundaries) < 4:
            passages.append(paragraph)
            continue
        # Use overlapping four-sentence windows and preserve the original whitespace.
        starts = [0] + [match.end() for match in boundaries]
        ends = [match.start() for match in boundaries] + [len(paragraph)]
        passages.extend(
            paragraph[starts[index]:ends[index + 3]] for index in range(len(starts) - 3)
        )
    return list(dict.fromkeys(passages))


def _terms(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.casefold()))


def _rank_passages(claim: str, passages: list[str]) -> list[str]:
    if len(passages) <= MAX_PASSAGES:
        return passages
    claim_terms = _terms(claim)
    passage_terms = [_terms(passage) for passage in passages]
    frequency = Counter(term for terms in passage_terms for term in terms)
    scores = [
        sum(
            math.log((1 + len(passages)) / (1 + frequency[term])) + 1
            for term in sorted(claim_terms & terms)
        )
        for terms in passage_terms
    ]
    order = sorted(range(len(passages)), key=scores.__getitem__, reverse=True)
    return [passages[index] for index in order[:MAX_PASSAGES]]


@lru_cache(maxsize=1)
def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install the dependencies with python -m pip install -r requirements.txt.") from exc
    return torch


def _resolve_device(device: str) -> str:
    if device == "cpu":
        return device
    cuda = _torch().cuda.is_available()
    if device == "cuda" and not cuda:
        raise RuntimeError("CUDA is unavailable. Use --device cpu or enable a CUDA runtime.")
    return "cuda" if cuda else "cpu"


@lru_cache(maxsize=1)
def _load_model(model: str, device: str):
    try:
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the dependencies with python -m pip install -r requirements.txt.") from exc

    revision = MODEL_REVISIONS[model]
    try:
        config = AutoConfig.from_pretrained(model, revision=revision)
        if config.id2label != NLI_LABELS:
            raise ValueError(f"Unexpected NLI labels for {model}@{revision}: {config.id2label}")
        tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        classifier = AutoModelForSequenceClassification.from_pretrained(
            model, revision=revision, config=config, use_safetensors=True
        ).to(device).eval()
    except (OSError, ImportError, ValueError, RuntimeError) as exc:
        raise RuntimeError(
            f"Could not load {model}@{revision} on {device}. The first run needs internet "
            f"access and space for the model cache. Details: {exc}"
        ) from exc
    return tokenizer, classifier


def _score_passages(
    passages: list[str], claim: str, model: str, device: str
) -> Iterator[tuple[str, str, float]]:
    torch = _torch()
    tokenizer, classifier = _load_model(model, device)
    limit = min(512, tokenizer.model_max_length, classifier.config.max_position_embeddings)
    for start in range(0, len(passages), BATCH_SIZE):
        # Encode complete pairs, then skip any that would need truncation.
        batch = []
        original = []
        for passage in passages[start:start + BATCH_SIZE]:
            pair = tokenizer(passage, claim, truncation=False, verbose=False)
            if len(pair["input_ids"]) <= limit:
                batch.append(pair)
                original.append(passage)
        if not batch:
            continue
        inputs = tokenizer.pad(batch, padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = classifier(**inputs).logits
            scores, labels = logits.softmax(dim=-1).max(dim=-1)
        for passage, index, score in zip(original, labels.tolist(), scores.tolist()):
            yield passage, classifier.config.id2label[index], score


def _verdict(claim: str, predictions: Iterator[tuple[str, str, float]]) -> ClaimResult:
    strongest: dict[str, tuple[float, str]] = {}
    uncertain = False
    for passage, label, score in predictions:
        if label == "neutral":
            uncertain |= score < DECISIVE_SCORE
            continue
        if score < DECISIVE_SCORE:
            uncertain = True
        elif label not in strongest or score > strongest[label][0]:
            strongest[label] = (score, passage)

    if len(strongest) == 2:
        return ClaimResult(claim=claim, verdict="unsupported", evidence=None,
                           reason="conflicting_evidence")
    if "entailment" in strongest:
        return ClaimResult(claim=claim, verdict="supported", evidence=strongest["entailment"][1],
                           reason="entailed")
    if "contradiction" in strongest:
        return ClaimResult(claim=claim, verdict="contradicted", evidence=strongest["contradiction"][1],
                           reason="contradicted")
    reason = "uncertain_inference" if uncertain else "insufficient_evidence"
    return ClaimResult(claim=claim, verdict="unsupported", evidence=None, reason=reason)


def check_grounding(
    reference: str, answer: str, *, device: str = "auto", model: str = DEFAULT_MODEL
) -> list[ClaimResult]:
    """Return grounded verdicts in answer order, using only supplied reference passages."""
    if not isinstance(reference, str) or not isinstance(answer, str):
        raise TypeError("reference and answer must be strings")
    if device not in DEVICES:
        raise ValueError(f"device must be one of {', '.join(DEVICES)}")
    if not isinstance(model, str) or model not in MODEL_REVISIONS:
        raise ValueError(f"model must be one of {', '.join(MODEL_REVISIONS)}")

    claims = extract_claims(answer)
    if not claims:
        return []
    passages = _passages(reference)
    if not passages:
        return [_verdict(claim, iter(())) for claim in claims]

    selected_device = _resolve_device(device)
    return [
        _verdict(claim, _score_passages(_rank_passages(claim, passages), claim, model, selected_device))
        for claim in claims
    ]
