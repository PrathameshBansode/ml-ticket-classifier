import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

# 1. Labelled dataset (40 tickets across 4 classes)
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

texts = [text for text, _ in tickets]
labels = [label for _, label in tickets]

# 2. Hold out 20% (2 per class) as the untouched final test set
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, stratify=labels, random_state=42
)

# 3. Chain vectorizer + classifier to block data leakage
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000)),
])

# 4. 5-fold cross-validation strictly on the 32 training tickets
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
print(f"5-fold CV accuracy (train): {cv_scores.mean():.2f} +/- {cv_scores.std():.2f}")

# 5. Train once on X_train, evaluate once on X_test
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\nTest Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("Confusion Matrix (rows=true, cols=predicted):")
print(model.classes_)
print(confusion_matrix(y_test, y_pred, labels=model.classes_))

# 6. Inspect the top weighted clues per category
feature_names = np.array(model.named_steps["tfidf"].get_feature_names_out())
coefs = model.named_steps["clf"].coef_
print("\nTop learned clues per category:")
for idx, label in enumerate(model.classes_):
    top_idx = np.argsort(coefs[idx])[-5:][::-1]
    print(f"  {label:8s}: {', '.join(feature_names[top_idx])}")

# 7. Interactive test loop
print("\nType a ticket message to classify (or 'quit' to exit):")
while True:
    msg = input("> ").strip()
    if not msg or msg.lower() == "quit":
        break
    probs = model.predict_proba([msg])[0]
    best = int(np.argmax(probs))
    print(f"  Predicted: {model.classes_[best]} ({probs[best]*100:.1f}% confidence)")
    ranking = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)
    print("  All:", ", ".join(f"{k}={v*100:.0f}%" for k, v in ranking))
