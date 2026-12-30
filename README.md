![AI Support Agent — Draft a reply, show the evidence and decide when to hand off](docs/cover.svg)

# AI Support Agent

**When should a support agent hand a conversation to a person?** This Python prototype classifies a customer message, retrieves similar AppleSupport conversations and drafts a reply. A separate policy decides whether the draft is eligible for automatic handling. The caller gets the draft, supporting thread IDs and a reason for the decision. Nothing is posted to a customer.

[Architecture](#architecture) · [Data flow](#data-flow) · [Quick start](#quick-start) · [Evaluation](#evaluation) · [Offline checks](#offline-checks) · [Decision log](reports/decision_log.md)

## Architecture

![Incoming messages and historical threads feed a Gemini draft and a separate routing policy](docs/architecture.svg)

| Stage | Code | What happens |
| --- | --- | --- |
| Prepare history | [Filter CSV](scripts/download_data.py) · [Rebuild threads](scripts/build_threads.py) | Select brand tweets and related messages, follow reply IDs and flag threads ending with a brand response. |
| Classify | [classify.py](src/classify.py) | Ask Gemini for one of ten intents, a confidence value and a reason. Unknown intent names become `other`. |
| Retrieve | [retrieve.py](src/retrieve.py) | Build a TF-IDF index on first use from each eligible thread’s first customer turn. Rank the incoming message by cosine similarity. |
| Draft | [draft_reply.py](src/draft_reply.py) | Send the message, intent and matching conversation turns to Gemini. With no matches, the prompt asks for cautious general guidance. |
| Route | [escalate.py](src/escalate.py) | Evaluate policy rules in order. The first failing check determines the handoff reason. |
| Return | [pipeline.py](src/pipeline.py) | Return a Python dictionary. The caller decides what to do with it. |

The index uses unigrams and bigrams with up to 5,000 features. It lives in memory for the life of the process. Restart the process after rebuilding the threads.

## Data flow

![Illustrative trace showing why an agent with 0.88 intent confidence still escalates a case with 0.46 retrieval similarity](docs/data-flow.svg)

### Two thresholds, two decisions

A conversation can be useful context for a draft and still be too weak to justify an automatic reply. These are the defaults in [config.yaml](config.yaml).

| Check | Rule | Effect |
| --- | --- | --- |
| Retrieval | Similarity ≥ 0.35 | Keep up to five matching conversations for drafting. |
| Intent policy | `account_security` | Always flag for review. |
| Classifier confidence | Below 0.75 | Flag for review. |
| Strongest match | Below 0.50 | Flag for review. No matches count as 0. |
| All routing checks pass | No policy exception and both scores meet their thresholds | Return `escalate=False`. |

The pipeline drafts **before** it applies the policy, even for account security. Confidence is model-reported. The thresholds are manually chosen and have not been calibrated against production outcomes.

### Output contract

| Field | Meaning |
| --- | --- |
| `message` | Original input |
| `intent`, `intent_confidence` | Predicted category and reported confidence |
| `reply` | Draft response, including when escalation is required |
| `grounding_threads` | IDs of historical conversations supplied to the drafting model |
| `escalate`, `escalate_reason` | Boolean routing recommendation and the rule that decided it |

## Quick start

Use Python 3.10+ and run commands from the repository root. To try the policy without Gemini or Kaggle, jump to [offline checks](#offline-checks).

```bash
git clone https://github.com/harshh917/AI_Support_Agent.git
cd AI_Support_Agent
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then install the dependencies.

```bash
python -m pip install -r requirements.txt
```

### Getting the dataset

Download [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) and place the extracted CSV at `data/raw/twcs.csv`. The first script reads the local file. It does not fetch it from Kaggle.

```bash
python scripts/download_data.py
python scripts/build_threads.py
```

This produces `data/processed/brand_subsample.csv` followed by `data/processed/threads.jsonl`. The reported AppleSupport run contained 106,860 brand tweets and 106,623 customer messages, grouped into 71,386 threads. The filter reads the full CSV into memory. The current `max_threads` setting does not enforce a hard cap on the final thread count.

**What “resolved” means here.** A thread with at least two turns that ends in a brand reply is eligible for retrieval. The builder follows the first reply when the conversation branches. Neither signal proves that the customer’s problem was solved.

### Run a message

Create a local `.env` using [.env.example](.env.example) as a guide and set `GEMINI_API_KEY`. Check that the model IDs under `model` in [config.yaml](config.yaml) are available to your account. Keep your key out of Git.

```bash
python -m src.pipeline "My iPhone battery drains quickly after the update."
```

Or call it from Python.

```python
from src.pipeline import run

result = run("My order hasn't arrived after two weeks.")
print(result["intent"], result["grounding_threads"])
print(result["escalate"], result["escalate_reason"])
print(result["reply"])
```

Live calls send the message and, for drafting, retrieved conversation text to Gemini. Use data you have permission to share. Calls can consume quota.

## Evaluation

**The majority guess gets 86 of 200 messages right while ignoring nine intents.** That makes macro F1, which gives each class equal weight, particularly useful here.

| Reported intent baseline | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Always predict `app_media_issue` | 43% | 0.06 | 0.26 |
| TF-IDF + balanced logistic regression | 46% | 0.31 | 0.44 |

These are [reported baseline results](reports/report.md). The logistic regression model uses weak keyword labels. The [200-example set](eval/golden_set/golden.jsonl) contains 126 short and 74 long threads with model-assisted labels that need independent review. The training and evaluation data come from the same corpus, so check overlap before drawing conclusions about generalisation.

**Gemini evaluation is incomplete.** The original run hit a daily quota. There is no full-set Gemini accuracy, reply-quality score or human agreement result to report.

### Reproduce the evaluation

With the processed data and key configured, train the local baseline first. Start with five live examples.

```bash
python -m scripts.train_baseline
python -m eval.metrics --golden eval/golden_set/golden.jsonl --llm-limit 5
python -m eval.llm_judge --golden eval/golden_set/golden.jsonl --limit 5 --out eval/golden_set/judge_scores.jsonl
```

- `eval.metrics` runs both baselines first. The LLM limit defaults to 10. **Zero means all examples.** Results are cached by message in `eval/results_cache.jsonl`. Use a fresh cache when changing models, prompts or thresholds.
- The [judge](eval/llm_judge.py) scores cached replies on groundedness, relevance, actionability and tone from 1 to 5. The explicit output path above matches the agreement script.
- After independently scoring the same replies in `eval/golden_set/human_scores.jsonl`, run `python -m eval.judge_agreement` for quadratic-weighted Cohen’s kappa and mean absolute error. See the [scoring instructions](eval/judge_agreement.py).

<details>
<summary><strong>Intent taxonomy and label counts</strong></summary>

| Intent | Examples |
| --- | ---: |
| `app_media_issue` | 86 |
| `keyboard_input` | 21 |
| `battery_power` | 18 |
| `software_update` | 16 |
| `device_hardware` | 13 |
| `how_to_support` | 13 |
| `connectivity` | 12 |
| `purchase_order` | 9 |
| `account_security` | 7 |
| `other` | 5 |

The primary symptom determines the label. Battery drain after an update is `battery_power`. An app failing after an update is `app_media_issue`. See the [label schema](eval/golden_set/README.md).

</details>

## Offline checks

After installing dependencies, run this snippet from the repo root. It exercises the actual routing policy without a key, dataset or model call.

```python
from src.escalate import decide

def review(intent, confidence, similarity):
    return decide(
        {"intent": intent, "confidence": confidence},
        {"max_grounding_similarity": similarity},
    )["escalate"]

assert review("account_security", 1.0, 1.0)
assert review("battery_power", 0.74, 0.90)
assert review("battery_power", 0.88, 0.46)
assert not review("battery_power", 0.75, 0.50)
```

For the [pytest suite](tests/test_pipeline.py), the classifier is mocked but the Gemini client still initialises on import. The baseline test also loads `data/processed/baseline_clf.pkl`. With the trained baseline and key present, use `python -m pytest -q`.

To run the suite offline without training on the dataset, save the following as `smoke.py` in the repository root and run `python smoke.py`. The temporary model only checks the code path and is discarded after the tests.

```python
import os
import tempfile
from pathlib import Path

os.environ["GEMINI_API_KEY"] = "offline-test-only"
import pytest
import src.classify as classifier

with tempfile.TemporaryDirectory() as tmp:
    classifier.BASELINE_MODEL_PATH = Path(tmp) / "smoke.pkl"
    classifier.train_simple_baseline(
        ["battery drain", "app crash", "battery low", "media app"],
        ["battery_power", "app_media_issue"] * 2,
    )
    raise SystemExit(pytest.main(["-q", "tests"]))
```

## Further work

- Review ambiguous and low-frequency labels with human annotators.
- Split conversations by thread before training and retrieval evaluation.
- Compare lexical and semantic retrieval on the same held-out cases.
- Measure how often the agent misses a necessary handoff before adjusting thresholds.

[Evaluation report](reports/report.md) · [Engineering decisions](reports/decision_log.md) · [Golden-set preparation](scripts/build_golden_set.py)
