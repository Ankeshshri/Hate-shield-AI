import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# Load cleaned dataset
df = pd.read_csv("cleaned_dataset.csv")

df = df.dropna(subset=["processed_tweet"])
df = df[df["processed_tweet"].str.strip() != ""]


# Features & Labels
X = df["processed_tweet"]
y = df["class"]

# Convert text to TF-IDF features
vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1,2))
X_vectors = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_vectors, y, test_size=0.2, random_state=42
)

# ---------------------------
# MODEL 1: LOGISTIC REGRESSION
# ---------------------------

log_model = LogisticRegression(max_iter=2000, class_weight="balanced")
log_model.fit(X_train, y_train)

log_pred = log_model.predict(X_test)
log_acc = accuracy_score(y_test, log_pred)

print("\n===== Logistic Regression =====")
print("Accuracy:", log_acc)
print("\nClassification Report:\n", classification_report(y_test, log_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, log_pred))

# ---------------------------
# MODEL 2: SVM (Linear Kernel)
# ---------------------------

svm_model = SVC(kernel="linear", class_weight="balanced")
svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)

print("\n===== SVM Model =====")
print("Accuracy:", svm_acc)
print("\nClassification Report:\n", classification_report(y_test, svm_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, svm_pred))

# ---------------------------
# SAVE BEST MODEL + VECTORIZER
# ---------------------------

# Choose the better model (SVM is usually better for text)
best_model = svm_model if svm_acc >= log_acc else log_model

# Save model
with open("hate_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

# Save vectorizer
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModel and vectorizer saved successfully!")
print("Saved as: hate_model.pkl  and  vectorizer.pkl")
