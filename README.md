# Support Ticket Classifier (Milestone 1 — Classical ML Baseline)

A hands-on supervised text classification lab built with `scikit-learn 1.10.0` to study how TF-IDF pipelines behave, fail, and improve under controlled single-variable experiments.

## What's Inside

- **`ticket_classifier.py`** — Leak-free `Pipeline` (`TfidfVectorizer` + `LogisticRegression`) on 40 synthetic support tickets across 4 classes (`account`, `billing`, `bug`, `feature`), with weight inspection (`coef_`) and an interactive CLI loop.
- **`compare_models.py`** — Side-by-side benchmark of 6 model/feature configurations using 5-fold stratified cross-validation and an untouched 20% test split (8 tickets, `random_state=42`).

## Setup & Run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python ticket_classifier.py
python compare_models.py
```

## Experiment Results

### 1. Stop-Word Ablation (`ticket_classifier.py`)

Before removing stop words, top learned clues were dominated by filler words (`account`: `my, all, how, from, and`; `bug`: `the, when, after, entering, freezes after`; `feature`: `add, support, please add, for, please`). Adding `stop_words="english"` flipped the adversarial billing prompt:

| Test Message | Before Stop Words | After (`stop_words="english"`) |
|---|---|---|
| `How do I get my refund and payment from all orders` | `account` 37.2% *(wrong)* | `billing` 37.9% *(correct)* |
| `Please fix the app when it crashes after opening` | `bug` 35.3% | `bug` 33.5% |
| `Razorpay debited my wallet twice` | `billing` 34.3% | `billing` 34.5% |
| `paisa kat gaya par plan activate nahi hua` | `billing` 31.6% | `billing` 33.8% |

### 2. Model & Feature Comparison (`compare_models.py`)

| Experiment | 5-fold CV (32 train) | Test (8 unseen) |
|---|---|---|
| 1. Words baseline (LogReg default) | 31.9% (+/-11.4%) | 50.0% (4/8) |
| 2. Stop words removed (LogReg default) | 33.8% (+/-13.2%) | 50.0% (4/8) |
| 3. Stop words + STRONG brake (`alpha=10` / `C=0.1`) | 22.4% (+/-9.0%) | 50.0% (4/8) |
| 4. Stop words + WEAK brake (`alpha=0.1` / `C=10`) | 33.8% (+/-13.2%) | 50.0% (4/8) |
| 5. Char n-grams 3-5 (LogReg default) | 37.6% (+/-7.7%) | 37.5% (3/8) |
| 6. Stop words + MultinomialNB | 33.8% (+/-13.2%) | 50.0% (4/8) |

## Key Engineering Lessons & Known Limits

- **Small test splits lie:** The underfit strong-brake model scored 22.4% on CV (below a 25% random guess) yet tied for 1st on the 8-ticket test split (50.0%).
- **Exact-token & synonym limits:** `plans` does not match singular `plan`, and terms like `Razorpay`, `debited`, or `wallet` are unseen out-of-vocabulary tokens.
- **Code-mixing limits:** Hinglish inputs fall back almost entirely to lone English words like `plan`.
- **Single-word collisions:** Shared keywords (`export`, `email`, `address`) override broader ticket intent on small training data.
- **Confidence gating needed:** Low probabilities (under 38% on adversarial/OOV tests) should route to manual review instead of auto-assignment.

## Roadmap

- **Milestone 2:** Scale to real multi-thousand-row text data (`20 Newsgroups`), measure overfitting curves, and inspect high-confidence errors.
- **Milestone 3:** Replace TF-IDF with dense semantic embeddings and serve predictions behind a FastAPI REST endpoint.
