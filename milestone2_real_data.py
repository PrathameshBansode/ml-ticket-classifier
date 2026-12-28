import inspect
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

CATEGORIES = [
    "comp.os.ms-windows.misc",
    "comp.sys.ibm.pc.hardware",
    "rec.autos",
    "sci.electronics",
]

def load_clean(subset):
    raw = fetch_20newsgroups(
        subset=subset,
        categories=CATEGORIES,
        remove=("headers", "footers", "quotes"),
    )
    # Removing headers/footers/quotes leaves a few empty posts—drop them
    pairs = [(t, y) for t, y in zip(raw.data, raw.target) if t.strip()]
    texts = [t for t, _ in pairs]
    labels = np.array([y for _, y in pairs])
    return texts, labels, raw.target_names

def make_logreg(alpha_val):
    params = inspect.signature(LogisticRegression).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=alpha_val, max_iter=1000)
    return LogisticRegression(C=1.0 / alpha_val, max_iter=1000)

print("Loading 20 Newsgroups dataset (first run downloads ~14 MB once)...")
X_train, y_train, class_names = load_clean("train")
X_test, y_test, _ = load_clean("test")
print(f"Loaded {len(X_train)} train posts and {len(X_test)} test posts.\n")

# Regularization sweep: strong brake -> very weak brake
settings = [
    ("strong  (alpha=10  / C=0.1)", 10.0),
    ("default (alpha=1   / C=1  )", 1.0),
    ("weak    (alpha=0.1 / C=10 )", 0.1),
    ("v.weak  (alpha=0.01/ C=100)", 0.01),
]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print(f"{'Brake strength':28s} | {'Train acc':9s} | {'5-fold CV':18s} | {'Test acc'}")
print("-" * 74)

best_cv = -1.0
best_name = ""
best_model = None

for label, alpha_val in settings:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            min_df=2,
        )),
        ("clf", make_logreg(alpha_val)),
    ])
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    pipe.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, pipe.predict(X_train))
    test_acc = accuracy_score(y_test, pipe.predict(X_test))
    print(
        f"{label:28s} | {train_acc*100:8.1f}% | "
        f"{cv_scores.mean()*100:5.1f}% (+/-{cv_scores.std()*100:4.1f}%) | "
        f"{test_acc*100:5.1f}%"
    )
    if cv_scores.mean() > best_cv:
        best_cv = cv_scores.mean()
        best_name = label
        best_model = pipe

print(f"\nSelected by CV (not test!): {best_name}")
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)

print("\nTest Classification Report:")
print(classification_report(y_test, y_pred, target_names=class_names))

print("Confusion Matrix (rows=true, cols=predicted):")
print(class_names)
print(confusion_matrix(y_test, y_pred))

# Top 8 clues per category
feature_names = np.array(best_model.named_steps["tfidf"].get_feature_names_out())
coefs = best_model.named_steps["clf"].coef_
print("\nTop learned clues per category:")
for idx, name in enumerate(class_names):
    top_idx = np.argsort(coefs[idx])[-8:][::-1]
    print(f"  {name:26s}: {', '.join(feature_names[top_idx])}")

# Inspect 5 most confident mistakes on the held-out test set
wrong_idx = np.where(y_pred != y_test)[0]
wrong_conf = y_proba[wrong_idx, y_pred[wrong_idx]]
top_wrong = wrong_idx[np.argsort(wrong_conf)[::-1][:5]]

print(f"\nTotal test mistakes: {len(wrong_idx)} / {len(y_test)}")
print("5 most confident mistakes:")
for i in top_wrong:
    snippet = " ".join(X_test[i].split())[:140]
    print(
        f"  [true={class_names[y_test[i]]} | pred={class_names[y_pred[i]]} "
        f"({y_proba[i, y_pred[i]]*100:.0f}%)] {snippet}..."
    )
