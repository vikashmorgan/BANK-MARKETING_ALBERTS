# Bank Marketing — ML class final project

ML for Business (Albert School × Politecnico di Milano).

**Question:** will a customer subscribe to a term deposit after a phone campaign call?
Each row is one customer contacted in a Portuguese bank's phone campaigns (May 2008 – Nov 2010).
Target `y` (yes/no), 11.7% yes. Features: age, job, marital, education, balance, housing and personal
loan, contact type, month, calls this campaign, days since last contact, previous outcome.
Full description and citation in `bank-names.txt`.

**Success:** F2 ≥ 0.50 on the test set, and a lower total campaign cost than calling everyone.

## Data

The CSV is not in the repo (`.gitignore`). Download *Bank Marketing* from the UCI Machine Learning
Repository (https://archive.ics.uci.edu/dataset/222/bank+marketing) and put `bank-full.csv`
(45,211 rows, `;`-separated) in `data/`.

## Run

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open `evaluation_report.ipynb` in VS Code, select the `.venv` kernel, and run all cells.

## So far

- 60 / 20 / 20 stratified split (train / validation / test), seed 42.
- `duration` is dropped: it is only known once the call is over, so it leaks the answer.
- Logistic regression (scaled numbers, one-hot categories): CV AUC 0.761 ± 0.008, validation AUC 0.769.
- At the default 0.5 threshold, recall on "yes" is only 0.19 (F2 0.22): the threshold must move toward recall.
- Baseline (always "no"): 88% accuracy but 0 recall, so accuracy alone is misleading here.

## Source

S. Moro, R. Laureano and P. Cortez, *Using Data Mining for Bank Direct Marketing: An Application of
the CRISP-DM Methodology*, ESM 2011.
