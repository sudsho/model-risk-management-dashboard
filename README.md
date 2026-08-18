# model-risk-management-dashboard

**SR 11-7 aligned Model Risk Management (MRM) platform for banks.**
Inventory, validation reports, challenger vs champion comparison,
sign-off workflow, drift alerts, and a tamper-evident audit trail. Built
on MLflow 2.11, Evidently 0.4, Postgres 15, FastAPI 0.110, Streamlit
1.33.

## Why this exists

Every regulated bank runs into the same problem when it starts shipping
ML: risk, compliance, and audit want to see a controlled lifecycle
around every model that touches a customer decision, and modelers want
to keep shipping. SR 11-7 (Federal Reserve, 2011) is the guidance that
sets the bar. A working MRM platform makes the SR 11-7 lifecycle
inspectable, programmable, and, importantly, boring: routine tasks like
"is this model still calibrated?" become a query, not a two-week
project.

The features here are aimed at Tier 1 credit-decisioning models
(Give-Me-Some-Credit as the demo dataset, with an HMDA fair-lending
stub) but the primitives generalize to any regulated ML use case.

## What is included

- **Model inventory** with SR 11-7 metadata: tier, owner, use case, PII
  scope, retention. `src/mrm/inventory.py`
- **Tier assessment** rubric mapped to Tier 1 / 2 / 3 controls.
  `src/mrm/tiering.py` + `configs/mrm_tiers.yaml`
- **Structured validation reports**: performance stability, discrimination,
  sensitivity, benchmark. `src/mrm/validation.py`
- **Challenger vs champion runner** with bootstrap AUC-diff CI and
  business KPI (approval rate, expected loss). `src/mrm/challenger.py`
- **Drift monitoring**: feature drift (Evidently or KS fallback),
  prediction drift (Wasserstein), data quality. `src/mrm/drift.py`
- **Threshold-driven alerts** with Slack / PagerDuty / email hooks.
  `src/mrm/alerts.py`
- **Sign-off workflow** state machine (draft -> submitted -> under
  review -> validator approved -> stakeholder approved -> production).
  `src/mrm/signoff.py`
- **Append-only, hash-chained audit trail** with tamper detection.
  `src/mrm/audit_trail.py`
- **HMDA fair-lending stub** with disparate-impact 4/5 rule.
  `src/mrm/fair_lending.py`
- **FastAPI** endpoints and a **Streamlit** dashboard on top.
- **MLflow** for run + artifact tracking, **Postgres** for state, **MinIO**
  as an S3 stand-in, **Terraform** for AWS deploy (RDS + S3 + IAM).

## Architecture

```
             +--------------------+       +---------------------+
             |   Streamlit MRM    | <---> |     FastAPI          |
             |     Dashboard      |       |  /models /validate   |
             +---------+----------+       |  /challenger /signoff|
                       |                  |  /drift /audit       |
                       v                  +---+------------------+
                       |                      |
             +---------+---+          +-------+--------+
             |  Postgres   | <------- |    MLflow      |
             |  (mrm state)|          |  (runs+model)  |
             +-------------+          +--------+-------+
                                               |
                                               v
                                        +-------------+
                                        |    S3       |
                                        |  (artifacts)|
                                        +-------------+
```

## SR 11-7 lifecycle -> code

```
[owner]                [validator]              [stakeholder]        [ops]
   |                        |                         |                 |
   |   register model       |                         |                 |
   |----------------------->|                         |                 |
   |                        |                         |                 |
   |   train + log to mlflow|                         |                 |
   |                        |                         |                 |
   |  submit_for_validation |                         |                 |
   |----------------------->|                         |                 |
   |                        |  performance,           |                 |
   |                        |  discrimination,        |                 |
   |                        |  sensitivity,           |                 |
   |                        |  benchmark,             |                 |
   |                        |  challenger, fair       |                 |
   |                        |  lending checks         |                 |
   |                        |                         |                 |
   |                        |  validator_approve      |                 |
   |                        |------------------------>|                 |
   |                        |                         | stakeholder_ap. |
   |                        |                         |---------------->|
   |                        |                         |                 | promote
   |                        |                         |                 |-> production
```

Every arrow above lands a row in `audit_events` with `prev_hash /
row_hash` so the sequence can be walked and verified later.

## Quick start

Runs on a laptop with no Docker, no Postgres, and no dataset download. The
store defaults to SQLite (`sqlite:///mrm.db`), and if the Kaggle
Give-Me-Some-Credit CSV is absent the loader falls back to a synthetic
dataset with the same schema and a realistic ~6.7% default rate, so the
whole lifecycle runs offline. Set `MRM_SYNTHETIC=0` to force the real file.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m training.train_champion      # logistic-regression scorecard
python -m training.train_challenger    # xgboost challenger
pytest -q                              # 26 tests
```

Verified output (synthetic data, CPU, seed 7):

```text
champion    auc=0.6963  ks=0.3050  brier=0.0577
challenger  auc=0.6551  brier=0.0596
26 passed in 9.6s
```

The challenger *loses* here (AUC lift -0.041, bootstrap 95% CI
[-0.067, -0.014], p=0.004), so the comparison verdict is `fail`: on this
data-generating process a linear scorecard already captures the signal
and the tree model does not clear the bar. That is the point of MRM: the
tool decides on evidence, not on who built which model.

Run the full champion-vs-challenger comparison directly:

```python
from src.mrm.data import load_gmsc, preprocess_gmsc, train_holdout_split, GMSC_TARGET
from models.credit_scorecard.model import fit as fit_champion
from models.xgb_challenger.model import fit as fit_challenger
from src.mrm import challenger

df = preprocess_gmsc(load_gmsc())
train, holdout = train_holdout_split(df, seed=7)
champ, chal = fit_champion(train), fit_challenger(train)
y = holdout[GMSC_TARGET].astype(int).values
report = challenger.compare(y, champ.predict_proba(holdout), chal.predict_proba(holdout))
print(report.verdict, report.auc_lift, report.auc_diff_ci, report.p_value)
```

### Full stack (MLflow registry + Postgres + dashboard)

```bash
cp .env.example .env
docker compose up -d postgres mlflow minio
make api           # http://localhost:8080/docs
make dashboard     # http://localhost:8501
```

The API and dashboard read the same SQLite/Postgres store, so you can
train locally, then bring up the services to inspect inventory,
validation reports, the sign-off queue, and drift trends.

## Screenshots

Placeholder for dashboard captures once the demo data is loaded:

- `docs/img/inventory.png`
- `docs/img/validation_report.png`
- `docs/img/challenger_vs_champion.png`
- `docs/img/drift_trend.png`

## Tests

```bash
pytest -q
```

Test suites cover inventory, validation report scoring, challenger
statistical comparison, sign-off workflow state transitions, drift
detection, audit-chain tamper detection, and FastAPI endpoints.

## Docs

- [docs/sr_11_7_mapping.md](docs/sr_11_7_mapping.md) - which code path
  implements which SR 11-7 principle
- [docs/validator_playbook.md](docs/validator_playbook.md) - how a
  validator uses this tool day to day
- [data/README.md](data/README.md) - dataset sourcing (GMSC + HMDA)

## Not in scope

- Full model documentation template (a real MRM shop has a formal Model
  Deck; the `validations.report` JSON is a start, not a replacement).
- SOC 2 / SOX / HIPAA control mapping. Use a GRC platform.
- Production credential vaulting. Env vars only.

## License

MIT. See [LICENSE](LICENSE).
