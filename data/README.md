# Data

Two public datasets sit under this folder. The raw CSVs are NOT checked
in (see `.gitignore`); this README tells you how to fetch them.

## give-me-some-credit
Kaggle competition dataset used as the champion training set for the
credit scorecard.

- URL: https://www.kaggle.com/c/GiveMeSomeCredit
- Target: `SeriousDlqin2yrs`
- Approx. 150K rows

Place `cs-training.csv` at `data/raw/gmsc/cs-training.csv`.

## HMDA sample
Home Mortgage Disclosure Act public LAR data, used for a fair-lending
disparate-impact stub. A pre-filtered 50K-row sample is fine.

- URL: https://ffiec.cfpb.gov/data-browser/
- Fields we use: `applicant_race`, `applicant_sex`, `action_taken`,
  `loan_amount`, `income`.

Place `hmda_sample.csv` at `data/raw/hmda/hmda_sample.csv`.
