# Grounded or Not

Support assistants can give plausible answers that go beyond the policy they were given. Grounded or Not extracts factual claims from an English answer, compares them with the supplied reference, and returns a verdict for each claim.

| Verdict | Meaning |
| --- | --- |
| `supported` | A reference passage entails the claim. |
| `contradicted` | A reference passage explicitly conflicts with the claim. |
| `unsupported` | The assessed passages provide insufficient, uncertain or conflicting evidence. |

Each result contains `claim`, `verdict`, `evidence` and `reason`. Evidence is an exact reference passage for support or contradiction and `null` for unsupported claims. Reason codes are `entailed`, `contradicted`, `insufficient_evidence`, `uncertain_inference` and `conflicting_evidence`.

## Install and run

Run the commands from the directory containing `checker.py`. Use Python 3.11 locally. The project uses PyTorch, Transformers, SentencePiece and pytest. In a CUDA notebook, keep the runtime's compatible PyTorch build.

```bash
python -m pip install -r requirements.txt
python main.py --demo
python main.py --reference policy.txt --answer answer.txt --json
python main.py --reference-text "Orders can be cancelled before dispatch." --answer-text "Orders can be cancelled before dispatch."
```

The first run downloads a public checkpoint and tokenizer from Hugging Face and caches them. Inference runs on the current machine. Specify `--device cpu` to force CPU, `--device cuda` to require CUDA, or use the default `--device auto`. Availability and runtime depend on the machine. Allow space for PyTorch, the cached checkpoint and inference memory.

| Model flag | Weights | License and pin |
| --- | ---: | --- |
| `cross-encoder/nli-MiniLM2-L6-H768` (default) | 328 MB | Apache-2.0 · [pinned files](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/tree/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d) |
| `cross-encoder/nli-deberta-v3-base` | 738 MB | Apache-2.0 · [pinned files](https://huggingface.co/cross-encoder/nli-deberta-v3-base/tree/6c749ce3425cd33b46d187e45b92bbf96ee12ec7) |

```python
from checker import check_grounding

results = check_grounding(
    "Orders can be cancelled before dispatch.",
    "Orders can be cancelled before dispatch.",
    device="cpu",
)
```

Example result:

```json
[
  {
    "claim": "Orders can be cancelled before dispatch.",
    "verdict": "supported",
    "evidence": "Orders can be cancelled before dispatch.",
    "reason": "entailed"
  }
]
```

The optional `model=` argument accepts the same model IDs as the CLI. A blank answer gives `[]`. A blank reference gives unsupported verdicts for any extracted claims. Non-string inputs raise `TypeError`.

## How verification works

1. Segment sentences and bullets, drop common filler, and split a narrow form of independent coordinated clauses.
2. Preserve exact reference passages. Score all candidates for short references and use lexical ranking to cap longer references at 12 candidates per claim.
3. Run batched NLI with each passage as the premise and the claim as the hypothesis. Validate the pinned model's label mapping, then report confident entailment or contradiction. Strong predictions on both sides produce `conflicting_evidence`.

Similarity brings relevant passages into consideration. A policy setting a deadline at 10 days and a claim setting it at 20 days may have almost identical wording. NLI estimates whether the passage actually implies or conflicts with the claim. The 0.80 cutoff is a heuristic on model scores. A model prediction can still be wrong at high scores.

## Tests and evaluation

```bash
python -m pytest -q -m "not integration"
python -m pytest -q -m integration
python evaluate.py --device cpu
```

The integration suite runs all three mandatory demos against the selected checkpoint, plus negation and a conditional policy. It uses MiniLM and automatic device selection by default. Set `GROUNDING_TEST_MODEL` or `GROUNDING_TEST_DEVICE` to override them.

The evaluation uses 11 original cases and 13 reference-labeled claims, including paraphrases, a compound answer, modified deadlines, absent information, negation, retained and removed conditions, and empty inputs. It reports each expected and actual verdict, false supported claims, claim extraction errors, and total warm checker runtime. Accuracy is correct verdicts divided by all labeled claims, including missed extractions in the denominator. Incorrect verdicts count matched claims with the wrong verdict. Extra extracted claims are reported separately, including any that received support. Runtime includes extraction, retrieval, tokenization and inference after model initialization and a warm-up.

### Observed local results

On Windows with Python 3.11.1, PyTorch 2.5.1+cpu and Transformers 4.51.3, all 29 lightweight tests and 5 real-model tests passed. MiniLM matched 12 of 13 expected verdicts across the 11 evaluation cases (92.3% on this set), with one incorrect verdict, zero false supported claims and zero missing or extra claims. The warm run took 0.77 seconds with `OMP_NUM_THREADS=4`. The CPU demo and custom CLI inputs also passed, including JSON parsing and exact evidence with Windows line endings. Kaggle, CUDA and DeBERTa results are pending.

The miss came from the notebook's custom input. The reference says orders can be cancelled before dispatch, and the claim says express delivery is free. The expected verdict is `unsupported`. MiniLM returned `contradicted`. The evaluation retains this case with its policy-based label.

## Kaggle and Colab

Import [demonstration.ipynb](demonstration.ipynb) into Kaggle. Open **Session options**, enable **Internet**, and set **Accelerator** to an available GPU. Choose **None** to test CPU. Supply your cloneable URL in `REPOSITORY_URL`. The notebook runs `git clone <YOUR_REPOSITORY_URL> /kaggle/working/grounded-or-not` and locates the project whether it is at the repository root or under `assignment/`. For an unpublished checkout, attach a Kaggle input containing the extracted source and set `PROJECT_DIR` to that directory under `/kaggle/input/`. [Kaggle notebook setup](https://www.kaggle.com/docs/notebooks)

Run the notebook cells from top to bottom. They install `requirements.txt`, initialize MiniLM, display the selected device, run the demo and a custom input, and execute pytest and evaluation. To compare models on Kaggle, uncomment the final cell or run the following from the project directory.

```bash
python evaluate.py --model cross-encoder/nli-deberta-v3-base --device cuda
```

In Colab, open the notebook and choose **Runtime → Change runtime type** to select a GPU, or keep the CPU runtime. Set `REPOSITORY_URL`, or upload the source and point `PROJECT_DIR` at the extracted directory under `/content/`. Run the same cells.

## Limitations

- English sentence splitting can misread abbreviations, wrapped lines and some punctuation. Shared subjects, nested coordination, indirect statements and references such as “this policy” may remain combined or lose context.
- Passage selection can miss a relevant paraphrase or scatter an exception across windows. Long pairs beyond the model token limit are skipped. Multi-step reasoning across separate passages is limited.
- NLI can misread deadlines, units, exceptions and dropped conditions. An unsupported verdict can reflect a retrieval miss or insufficient information. The checker has no customer question to establish which facts the answer should have included.
- With more time, build a larger independently labeled set focused on exceptions and qualifying language, then measure false support across both checkpoints before adjusting thresholds.
