
# The Target is	y: did the customer subscribe to a term deposit (yes/no). 11.7% yes.
# Each row is one customer contacted in a Portuguese bank's phone campaign (2008–2010).
# Features are	Age, job, marital, education, balance, housing/personal loan, contact type, month, number of calls this campaign, days since last contact, previous outcome.
# Success	A metric and a number, e.g. F2 ≥ 0.50 on the test set, and lower total campaign cost than calling everyone.


import pandas as pd
df = pd.read_csv("data/bank-full.csv", sep=";")
print(df.shape)                              # (45211, 17)
print(df["y"].value_counts(normalize=True)) 


from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

X = df.drop(columns=["y", "duration"])       # features, minus the leak
y = (df["y"] == "yes").astype(int)           # yes → 1, no → 0

# 60% train, 20% validation, 20% test, same yes-rate in each
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)

num_cols = X.select_dtypes("number").columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])
model = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
print(f"CV AUC: {scores.mean():.3f} ± {scores.std():.3f}")

# Part 3 Metrics

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (classification_report, fbeta_score, roc_auc_score,
                             ConfusionMatrixDisplay, RocCurveDisplay)

model.fit(X_train, y_train)
proba = model.predict_proba(X_val)[:, 1]     # probability of "yes"
pred  = (proba >= 0.5).astype(int)           # default threshold for now

ConfusionMatrixDisplay.from_predictions(y_val, pred)
print(classification_report(y_val, pred, digits=3))
print("F2 :", fbeta_score(y_val, pred, beta=2))
print("AUC:", roc_auc_score(y_val, proba))
RocCurveDisplay.from_predictions(y_val, proba)

dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print(classification_report(y_val, dummy.predict(X_val), zero_division=0))

