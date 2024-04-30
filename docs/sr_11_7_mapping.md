# SR 11-7 Principle Mapping

The Federal Reserve's SR 11-7 "Guidance on Model Risk Management" sits
on three pillars: model development, model validation, and governance
(policy, roles, controls). Each pillar decomposes into concrete
expectations. Below is the mapping from principle to the code path in
this repo that implements it.

## Pillar 1 - Model development, implementation, and use

| Principle | Where it lives |
|---|---|
| Sound conceptual basis: business use case documented before build | `configs/mrm_tiers.yaml` assessment rubric + `src/mrm/inventory.py::ModelMetadata.business_use_case` (required at registration) |
| Rigorous development and testing | `training/train_champion.py` + `training/train_challenger.py` with MLflow logging of AUC / KS / Brier |
| Data quality and appropriateness | `src/mrm/drift.py::data_quality` monitors missing rate + duplicates against thresholds |
| Ongoing testing (silent runs before production) | `src/mrm/challenger.py::compare` runs a challenger on the same holdout with bootstrap CI + business KPI |

## Pillar 2 - Model validation

| Principle | Where it lives |
|---|---|
| Independent validation | `src/mrm/signoff.py` requires a distinct `validator` role before `validator_approved`; API `POST /signoff` enforces the role |
| Evaluation of conceptual soundness | Structured report captured via `src/mrm/validation.py::ValidationReport` with performance, discrimination, sensitivity, benchmark sections |
| Ongoing monitoring | `src/mrm/drift_runner.py` scheduled runner + `src/mrm/alerts.py` threshold breach evaluation |
| Outcomes analysis (back-testing) | `src/mrm/validation.py::performance_stability` per time bucket |
| Benchmarking against alternatives | `src/mrm/validation.py::benchmark` and `src/mrm/challenger.py::compare` |

## Pillar 3 - Governance, policies, and controls

| Principle | Where it lives |
|---|---|
| Board / senior management oversight | `configs/mrm_tiers.yaml` requires CRO sign-off for Tier 1; enforced via `signoff.ALLOWED_TRANSITIONS` chain into `stakeholder_approved` |
| Roles and responsibilities: separation of duties | Distinct `role` values (`model_owner`, `validator`, `stakeholder`, `release_manager`) on every signoff row |
| Model inventory | `src/mrm/inventory.py::list_models` + Postgres `models` table |
| Policies and procedures | `docs/validator_playbook.md` documents the validator workflow |
| Documentation and reporting | Every validation is a JSON blob in `validations.report`; the dashboard renders it |
| Findings and remediation tracking | `signoffs.decision in {approve, reject, defer}` with comments; rejected validations transition back to `draft` |
| Audit trail | `src/mrm/audit_trail.py` append-only hash-chained log; `verify_chain` detects tampering |

## Tier assessment

The rubric in `configs/mrm_tiers.yaml` is a light adaptation of the OCC
tiering guidance sometimes overlaid on SR 11-7: high-materiality models
(credit decisioning, capital, pricing) land in Tier 1 and pull the full
stack of controls (semi-annual review, mandatory challenger, three-way
signoff, daily drift monitoring).

## What this repo intentionally does NOT do

- No SOC 2 / SOX / HIPAA control mapping in code. See a real GRC tool.
- No formal model documentation template (Model Document, sometimes
  called a "Model Deck"). The `validations.report` JSON is a starting
  point, not a substitute.
- No production credential vault. Set connection strings via env vars.

The point of this repo is to make the SR 11-7 lifecycle inspectable and
programmable, not to replace an enterprise MRM platform.
