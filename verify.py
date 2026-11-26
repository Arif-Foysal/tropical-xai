#!/usr/bin/env python
"""
Verify every manuscript claim encoded in paper_values.json against the JSON
outputs written by the experiments. Run from code/:

    python verify.py            # all experiments
    python verify.py e1 e2 ...  # selected experiments (+ 'misc')

Exits 0 when every claim checks out, 2 on any FAIL.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def load(name):
    with (RESULTS / name).open() as f:
        return json.load(f)


def check(key, op, value, tol, got, load, dataset=None):
    """Return (ok, msg)."""
    v = resolve(got, key)
    if v is None:
        return False, f"{key}: MISSING (dataset={dataset})"
    if op == "eq":
        ok = v == value
        if isinstance(value, bool):
            ok = bool(v) == value
        return ok, f"{key}={v} vs expected {value}"
    if op == "approx":
        ok = abs(v - value) <= tol
        return ok, f"{key}={v:.6g} vs {value} \u00b1 {tol}"
    if op == "approx_pct":
        return abs(v * 100 - value) <= tol, f"{key}={v*100:.1f}% vs {value}% \u00b1 {tol}"
    if op == "lt":
        return v < value, f"{key}={v:.6g} vs < {value}"
    if op == "gt":
        return v > value, f"{key}={v:.6g} vs > {value}"
    if op == "all_approx":
        return all(abs(x - value) <= tol for x in v), f"{key} all \u2264 {value} \u00b1 {tol}"
    return False, f"{key}: unknown op {op}"


def resolve(got, key):
    """Dotted key path into a loaded JSON doc, greedily re-joining segments
    so numeric keys like "0.9" survive the "." split."""
    segs = key.split(".")
    node = got
    i = 0
    while i < len(segs):
        found = None
        for j in range(i, len(segs)):
            cand = ".".join(segs[i:j + 1])
            if isinstance(node, dict) and cand in node:
                found = (cand, j)
                break
        if found is None:
            return None
        cand, j = found
        node = node[cand]
        i = j + 1
    return node


def derive_ci(records, method, ef, n_bootstrap=1000, seed=542):
    """Percentile-bootstrap 95% CI of mean Jaccard@3 over archived per-point,
    per-direction records (mirrors fig09_ci_stability.py). Returns (mean, lo, hi)."""
    rng = np.random.default_rng(seed)
    by_point = {}
    for r in records:
        if r["method"] == method and r["eps_frac"] == ef:
            by_point.setdefault(r["point_idx"], []).append(r["top3_jaccard"])
    if not by_point:
        return (float("nan"),) * 3
    vals = np.asarray([np.mean(v) for v in by_point.values()])
    boots = np.array([np.mean(rng.choice(vals, len(vals), replace=True))
                      for _ in range(n_bootstrap)])
    return (float(np.mean(vals)),
            float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)))


def main():
    spec = json.loads((ROOT / "paper_values.json").read_text())
    exp_spec = spec["experiments"]
    sel = set(sys.argv[1:]) if len(sys.argv) > 1 else set(exp_spec)
    total = fails = 0
    for exp, cs in exp_spec.items():
        if exp not in sel:
            continue
        title = {"e1": "E1 synthetic radius", "e2": "E2 Adult stability + CIs",
                 "e3_mechanisms": "E3 mechanism controls",
                 "e3_replication": "E3 replication (Table 6)",
                 "misc_metrics": "runtimes + memory"}[exp]
        print(f"\n== {title}")
        if "file" in cs:
            got = load(cs["file"])
        if "files" in cs:
            got = None
        for claim in cs["claims"]:
            total += 1
            if "table_row" in claim:
                row, ef, key = claim["table_row"], claim["eps"], claim["key"]
                ds, cohort, method = row["dataset"], row["cohort"], row["method"]
                doc = load(cs["files"][ds])
                agg_key = f"{cohort}__{method}__eps{ef}__{key}"
                v = doc["agg_summary"].get(agg_key)
                if v is None:
                    fails += 1
                    print(f"  [FAIL] {ds} {cohort}/{method} {agg_key}: MISSING")
                    continue
                if claim["op"] == "eq":
                    ok = v == claim["value"]
                elif claim["op"] == "approx":
                    ok = abs(v - claim["value"]) <= claim["tol"]
                else:
                    ok = False
                if ok:
                    print(f"  [OK]   {ds} {cohort:5s}/{method:9s} @{ef} = {v:.3f}")
                else:
                    fails += 1
                    print(f"  [FAIL] {ds} {cohort}/{method} @{ef} {agg_key} = {v:.3f} "
                          f"vs {claim['value']} \u00b1 {claim.get('tol', 0)}  ({claim.get('cite','')})")
                continue
            if "sampling_region" in claim:
                ds, method = claim["sampling_region"]["dataset"], claim["sampling_region"]["method"]
                doc = load(cs["files"][ds])
                s = doc["agg_summary"][f"std__{method}__eps0.9__perpt_jaccard_top3"]
                i = doc["agg_summary"][f"inaip__{method}__eps0.9__perpt_jaccard_top3"]
                ok = i - s >= claim["tol"] and i > 0.85
                if ok:
                    print(f"  [OK]   {ds} {method}: inaip {i:.3f} > std {s:.3f}")
                else:
                    fails += 1
                    print(f"  [FAIL] {ds} {method} sampling-region: std {s:.3f} -> inaip {i:.3f}")
                total += 1
                continue
            if "inaip_kshap_below_std" in claim:
                ok = True
                for ds in claim["inaip_kshap_below_std"]["datasets"]:
                    doc = load(cs["files"][ds])
                    s = doc["agg_summary"][f"std__kshap__eps0.9__perpt_jaccard_top3"]
                    i = doc["agg_summary"][f"inaip__kshap__eps0.9__perpt_jaccard_top3"]
                    if not (i < s):
                        ok = False
                        fails += 1
                        print(f"  [FAIL] inaip KernelSHAP < std on {ds}: inaip {i:.3f} "
                              f"vs std {s:.3f}")
                total += 1
                if ok:
                    print("  [OK]   inaip KernelSHAP below std on all datasets")
                continue
            if "radius_scale" in claim:
                rc = claim["radius_scale"]
                doc = load(cs["files"][rc["dataset"]])
                v = doc.get(rc["attr"])
                if v is None:
                    fails += 1
                    total += 1
                    print(f"  [FAIL] radius_scale {rc['dataset']} {rc['attr']}: MISSING")
                    continue
                ok = (v < rc["value"]) if rc["op"] == "lt" else (v > rc["value"])
                total += 1
                fails += (not ok)
                print(f"  [{'OK' if ok else 'FAIL'}]   {rc['dataset']} {rc['attr']} "
                      f"= {v:.4f} {'<' if rc['op']=='lt' else '>'} {rc['value']}  "
                      f"({claim.get('cite','')})")
                continue
            if "runtime.autograd_ratio" in claim["key"]:
                t = got["runtime"]["autograd_ms_med"] / got["runtime"]["streaming_ms_med"]
                v, op, value = t, claim["op"], claim["value"]
                ok = v > value
                print((" [OK]" if ok else " [FAIL]") + f"  autograd/streaming = {v:.2f}x "
                      f"({got['runtime']['autograd_ms_med']:.3f}/{got['runtime']['streaming_ms_med']:.3f} ms)")
                total += 1
                fails += (not ok)
                continue
            if "e2_ci.grad_ci_degenerate" in claim["key"]:
                m, lo, hi = derive_ci(got["records"], "streaming", 0.9)
                ok = abs(m - 1.0) < 1e-9 and abs(lo - 1.0) < 1e-9 and abs(hi - 1.0) < 1e-9
                print((" [OK]" if ok else " [FAIL]")
                      + f"  streaming CI = [{lo:.3f}, {hi:.3f}] degenerate at 1.0")
                total += 1
                fails += (not ok)
                continue
            if "e2_ci.kshap_lime_sep" in claim["key"]:
                k = derive_ci(got["records"], "ks", 0.9)
                l = derive_ci(got["records"], "lime", 0.9)
                ok = k[2] < l[1]
                print((" [OK]" if ok else " [FAIL]")
                      + f"  KS CI [{k[1]:.3f}, {k[2]:.3f}] < LIME CI [{l[1]:.3f}, {l[2]:.3f}] @0.9")
                total += 1
                fails += (not ok)
                continue
            if "streaming.flat_leq_0.9" in claim["key"]:
                vals = [got["jaccard"]["streaming"][str(ef)] for ef in (0.1, 0.5, 0.9)]
                ok = all(abs(x - 1.0) <= claim["tol"] for x in vals)
                print((" [OK]" if ok else " [FAIL]") + f"  streaming @ {{0.1,0.5,0.9}} = {[round(x,3) for x in vals]}")
                total += 1
                fails += (not ok)
                continue
            if "l1_toggle_similar" in claim["key"]:
                d, n = got["default_median"], got["noff_median"]
                ok = abs(d - n) <= claim["tol"]
                print((" [OK]" if ok else " [FAIL]") + f"  l1 default {d:.3f} vs l1-off {n:.3f}")
                total += 1
                fails += (not ok)
                continue
            ok, msg = check(claim["key"], claim["op"], claim["value"],
                            claim.get("tol", 0), got, load)
            # generic path (single-file experiments)
            if ok:
                print(f"  [OK]   {claim['key']} ({msg})")
            else:
                fails += 1
                print(f"  [FAIL] {claim['key']}: {msg}  ({claim.get('cite', '')})")
    print(f"\n{total - fails}/{total} claims passed")
    return 2 if fails else 0


if __name__ == "__main__":
    sys.exit(main())