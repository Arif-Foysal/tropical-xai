# tropical-xai — Certified Local Explanations for ReLU Networks

Companion code for the IEEE Access manuscript *"Certified Local Explanations for
ReLU Networks via Tropical Polytope Geometry"* (Access-2026-51377, revision).

For every trained ReLU MLP and every input, the method computes

- an **attribution vector** (any explanation method's output, plus the exact
  logit-gradient reference),
- the **Attribution Invariance Polytope (AIP)** — the closed-form cell of the
  activation-boundary arrangement on which *all* local linear models coincide,
- the **escape radius** `r(x0)` — the exact distance to the nearest explanation
  change, from an O(W·n)-memory streaming Jacobian pass, and
- a certified **local Lipschitz constant** of the attribution on the AIP.

`verify.py` re-derives **72/72 manuscript claims** from freshly executed
experiments — the same gate the revision used.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py            # full suite: e1 → e3 ×4 datasets → e2 → mechanisms → misc, then verify
python verify.py             # just re-check claims against results/*.json
```

Full run: ~30–60 min on a laptop (CPU only; no GPU needed). `SMOKE=1 python
run_all.py` runs a minutes-fast smoke config — but its reduced point counts
cannot meet the ±0.05 table tolerances (verify then reports the expected few
FAILs), so use it only to check plumbing, not numbers.

## Layout

```
tropical_core.py      numpy-only engine: ReLUMLP, streaming Jacobian, AIP, escape radius
experiments/          e1 (radius vs oracle), e2 (within-AIP stability, CIs),
                      e3_mechanisms (KernelSHAP definition-vs-estimator),
                      e3_replication (two-cohort protocol, 4 datasets),
                      misc_metrics (runtime/memory, radius scale, budgets)
verify.py             claim checker: every assertion carries its manuscript §-citation
paper_values.json     the 72 claims and expected values/tolerances
data/adult_model/     archived Adult MLP bundle (weights, X_test, y_test, radii)
data/raw/             COMPAS, German Credit, Diabetes-130 CSVs (Adult ships as the bundle)
figures/              manuscript figure reproducers (run via figures/run_all.py)
docs/README.original.md  the step-by-step rebuild tutorial from the pre-release package
```

## Figures

```bash
python figures/run_all.py              # all 8 (matplotlib; two need tectonic + pdftoppm)
python figures/run_all.py --only=fig04 # one figure, by manuscript figure number
```

Outputs land in `../manuscript/figs/` (created automatically).

## Data provenance

All raw CSVs are the byte-identical UCI/ProPublica files behind the paper's
revision artifacts (md5s recorded in the manuscript's revision bundle).
Adult is used through its archived trained bundle (`data/adult_model/`); the
other three datasets are retrained from `data/raw/` with pinned seeds, and the
seed-42 models reproduce the paper's models' test accuracies exactly.

## Citation

If you use this code, please cite the manuscript (DOI to be inserted here upon
acceptance; the Zenodo DOI of this repository will be identical in content).
