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

```bash
cp .env.example .env
make install
docker compose up -d postgres mlflow minio
make train-champion    # logs to MLflow
make train-challenger  # logs to MLflow
make api               # http://localhost:8080/docs
make dashboard         # http://localhost:8501
```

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
