# Validator Playbook

You are picking up a model that a modeler just submitted for review.
Here is what to do, in order.

## 1. Confirm the tier

Open the dashboard sidebar and go to `Inventory`. Filter by the model's
name. Confirm the tier matches the business case. If the model touches
credit decisioning, pricing, or regulatory capital and it is not Tier
1, push back on the owner before doing anything else.

You can re-run the assessment interactively:

```
POST /tier
{"answers": {"drives_credit_decision": true, "customer_facing": true, ...}}
```

## 2. Pull the training + holdout data

The model version row carries `training_data_ref` (an S3 or file URI).
Fetch the same version of the data. Do not use a fresh snapshot; you
are validating the artifact, not the pipeline behind it.

## 3. Reproduce the champion metrics

Run:

```
python -m training.train_champion --csv <path>
```

Compare AUC / KS / Brier against what the modeler reported in the
MLflow run they attached. A gap larger than 1% on AUC is a red flag.

## 4. Fill in the validation report

Sections you must populate:

- `performance_stability` - AUC per time bucket. Use
  `src.mrm.validation.performance_stability`.
- `discrimination` - AUC + KS + calibration by decile.
  `src.mrm.validation.discrimination`.
- `sensitivity` - perturb each feature by +/- 10% of std, measure
  prediction shift. `src.mrm.validation.sensitivity`.
- `benchmark` - compare against a single-feature baseline
  (e.g. `RevolvingUtilizationOfUnsecuredLines` alone).
  `src.mrm.validation.benchmark`.

Submit via `POST /validate`.

## 5. Run the challenger

For Tier 1 this is mandatory. Train the XGBoost challenger
(`python -m training.train_challenger`) and call `POST /challenger` with
the two score arrays over the same holdout.

Look for:

- AUC lift > 0 with the 95% bootstrap CI excluding zero
- Approval-rate shift under 5 percentage points (else operational risk)
- Expected loss delta acceptable to the business

## 6. Sign off

If everything passes, `POST /signoff` with:

```
{"validation_id": <id>, "to_status": "validator_approved",
 "role": "validator", "approver": "your.name"}
```

If it fails, use `to_status: "rejected"` with a `comment` explaining
what needs to change.

## 7. Verify the audit trail

Before you go home, `GET /audit` and confirm `chain_ok: true`. If it
returns false, escalate. Someone has tampered with the log.
