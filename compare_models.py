import inspect
import sklearn
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

print(f"scikit-learn version: {sklearn.__version__}\n")

tickets = [
    # bug
    ("App crashes immediately when I click the checkout button", "bug"),
    ("Getting a 500 internal server error on the dashboard page", "bug"),
    ("Login page freezes after entering my password", "bug"),
    ("Search results return blank even for valid keywords", "bug"),
    ("Export to PDF generates a corrupted unreadable file", "bug"),
    ("Notifications stopped arriving after the latest update", "bug"),
    ("Profile image upload throws a timeout exception", "bug"),
    ("Dark mode makes the dropdown text invisible on mobile", "bug"),
    ("API endpoint returns null instead of user list", "bug"),
    ("Cart total shows NaN when I remove the last item", "bug"),
    # billing
    ("My UPI payment failed twice but money was deducted", "billing"),
    ("I was charged twice for my monthly subscription", "billing"),
    ("Please send the GST invoice for order 4821", "billing"),
    ("Refund for my cancelled plan has not reached my bank", "billing"),
    ("Credit card auto-renewal went through after cancellation", "billing"),
    ("Coupon code did not apply at checkout billing screen", "billing"),
    ("Need to update my billing address on the receipt", "billing"),
    ("Why is there an extra service fee on my invoice", "billing"),
    ("Unable to download last month payment statement", "billing"),
    ("Cancel my pro plan and refund the remaining days", "billing"),
    # account
    ("I forgot my password and reset link never arrived", "account"),
    ("Please change the email address linked to my profile", "account"),
    ("How do I enable two-factor authentication on my login", "account"),
    ("My account got locked after three failed OTP attempts", "account"),
    ("Delete my account and remove all personal data", "account"),
    ("Cannot sign in using Google SSO from my laptop", "account"),
    ("Phone number verification OTP is showing expired", "account"),
    ("Transfer workspace ownership to another admin user", "account"),
    ("My username is already taken even after deactivation", "account"),
    ("How can I log out from all active devices at once", "account"),
    # feature
    ("Please add dark mode support to the analytics view", "feature"),
    ("Would love a CSV export option for weekly reports", "feature"),
    ("Can you integrate Slack notifications for new alerts", "feature"),
    ("Add keyboard shortcuts to speed up navigation", "feature"),
    ("Support bulk editing instead of one row at a time", "feature"),
    ("It would help to schedule automated email summaries", "feature"),
    ("Please add a filter to search transactions by date range", "feature"),
    ("Feature request: webhook callbacks on status change", "feature"),
    ("Allow role-based read-only access for team viewers", "feature"),
    ("Any plans to launch an offline mode for the app", "feature"),
]

texts = [t for t, _ in tickets]
labels = [y for _, y in tickets]

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, stratify=labels, random_state=42
)

def make_logreg(strength="default"):
    params = inspect.signature(LogisticRegression).parameters
    # (alpha, C) pairs — alpha = 1 / C
    alpha_val, c_val = {
        "strong": (10.0, 0.1),
        "default": (1.0, 1.0),
        "weak": (0.1, 10.0),
    }[strength]
    if "alpha" in params:
        return LogisticRegression(alpha=alpha_val, max_iter=1000)
    return LogisticRegression(C=c_val, max_iter=1000)

experiments = [
    ("1. Words baseline (LogReg default)", Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", make_logreg("default")),
    ])),
    ("2. Stop words removed (LogReg default)", Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
        ("clf", make_logreg("default")),
    ])),
    ("3. Stop words + STRONG brake", Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
        ("clf", make_logreg("strong")),
    ])),
    ("4. Stop words + WEAK brake", Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
        ("clf", make_logreg("weak")),
    ])),
    ("5. Char n-grams 3-5 (LogReg default)", Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ("clf", make_logreg("default")),
    ])),
    ("6. Stop words + MultinomialNB", Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
        ("clf", MultinomialNB()),
    ])),
]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print(f"{'Experiment':40s} | {'5-fold CV':18s} | {'Test (8 unseen)'}")
print("-" * 78)

fitted = {}
for name, pipe in experiments:
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    correct = int(round(acc * len(y_test)))
    print(f"{name:40s} | {cv_scores.mean()*100:5.1f}% (+/-{cv_scores.std()*100:4.1f}%) | {acc*100:5.1f}% ({correct}/{len(y_test)})")
    fitted[name] = pipe

word_model = fitted["2. Stop words removed (LogReg default)"]
char_model = fitted["5. Char n-grams 3-5 (LogReg default)"]

print("\nExact 8 held-out X_test tickets (genuinely unseen):")
for text, true_label in zip(X_test, y_test):
    w_pred = word_model.predict([text])[0]
    c_pred = char_model.predict([text])[0]
    print(f"  [true={true_label:7s}] word={w_pred:7s} char={c_pred:7s} | {text}")
