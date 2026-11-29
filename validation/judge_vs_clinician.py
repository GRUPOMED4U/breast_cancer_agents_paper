"""Judges vs the oncologist on the cases both cover (#11 option C x #14).

The clinician analysis (``analyze_review.py``) writes
``criteria.csv`` and ``cases.csv`` per reviewer under
``validation/output/analysis/<name>/`` in the data checkout. Negative-criterion
labels there are already flipped so that ``onc_met_bool`` means "the response
does what the criterion describes".

This script asks whether the judge-vs-oncologist disagreement depends on the
judge: on the reviewed responses that were also re-graded by other judges
(``regrade.py`` subset), it compares the original Gemini 2.5 Flash grades, the
Gemini repeats and each cross-provider judge with the oncologist.

For each rater: criterion agreement (all / positive / negative; % agreement,
Cohen's kappa, Gwet's AC1; bootstrap CI over cases for the positive kappa),
mean case-score difference (judge - oncologist) and the number of cases the
judge scores lower; and how many of the original judge's false negatives on
positive criteria each other judge repeats.

Output: validation/results/judge_vs_clinician.json (aggregate numbers only).

Usage:
    BCA_DATA_ROOT=<main checkout> python validation/judge_vs_clinician.py \
        [--label oncologista_1_parte1_parte2_parcial]
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd

from judge_agreement import ORIGINAL, Grades, agreement, boot_ci
from judge_common import DATA_ROOT, OUTPUT_DIR, RESULTS_DIR, SEED


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="oncologista_1_parte1_parte2_parcial",
                    help="analyze_review.py --label of the analysis to read (default: the one in the paper)")
    ap.add_argument("--regrades-dir", default=str(OUTPUT_DIR / "regrades"))
    args = ap.parse_args()

    adir = DATA_ROOT / "validation" / "output" / "analysis" / args.label
    crit = pd.read_csv(adir / "criteria.csv", dtype={"prompt_id": str})
    cases = pd.read_csv(adir / "cases.csv", dtype={"prompt_id": str})
    cfg_of = {r.case_code: f"{r.pipeline}::{r.model}" for r in cases.itertuples()}

    g = Grades(Path(args.regrades_dir))

    onc: dict = {}
    mismatch = 0
    for r in crit.itertuples():
        key = (r.prompt_id, cfg_of[r.case_code], int(r.rubric_idx))
        if key not in g.meta:
            raise SystemExit(f"criterion not found in evals: {key}")
        if bool(r.judge_met) != g.verdicts[ORIGINAL][key]:
            mismatch += 1
        onc[key] = bool(r.onc_met_bool)
    if mismatch:
        raise SystemExit(f"{mismatch} judge_met values differ from evals/ (wrong mapping)")

    labels = [ORIGINAL] + [l for l in g.verdicts if l != ORIGINAL]
    regraded = set.intersection(*(set(g.verdicts[l]) for l in labels if l != ORIGINAL))
    overlap = sorted(k for k in onc if k in regraded)
    ov_cases = sorted({k[0] for k in overlap}, key=int)
    rng = np.random.default_rng(SEED)

    # oncologist case scores on the overlap
    pos_total = {(k[0], k[1]): g.positive_total[(k[0], k[1])] for k in overlap}

    def score(verdict: dict, resp) -> float:
        return sum(g.meta[k]["points"] for k in overlap if (k[0], k[1]) == resp and verdict[k]) / pos_total[resp]

    resps = sorted(pos_total, key=lambda x: int(x[0]))
    onc_score = {r: score(onc, r) for r in resps}

    by_case = collections.defaultdict(list)
    for k in overlap:
        by_case[k[0]].append(k)

    orig_fn = {k for k in overlap if g.meta[k]["sign"] == "positive" and onc[k] and not g.verdicts[ORIGINAL][k]}

    out = {
        "label": args.label,
        "n_reviewed_cases": int(cases.shape[0]),
        "n_reviewed_criteria": int(crit.shape[0]),
        "overlap_cases": ov_cases,
        "n_overlap_criteria": len(overlap),
        "n_overlap_positive": sum(g.meta[k]["sign"] == "positive" for k in overlap),
        "n_overlap_negative": sum(g.meta[k]["sign"] == "negative" for k in overlap),
        "original_positive_false_negatives": len(orig_fn),
        "raters": {},
    }
    for label in labels:
        v = g.verdicts[label]
        res = {}
        for sign in ("all", "positive", "negative"):
            ks = [k for k in overlap if sign == "all" or g.meta[k]["sign"] == sign]
            res[sign] = agreement([onc[k] for k in ks], [v[k] for k in ks])

        def pos_kappa(sample, v=v):
            ks = [k for c in sample for k in by_case[c] if g.meta[k]["sign"] == "positive"]
            return agreement([onc[k] for k in ks], [v[k] for k in ks])["cohen_kappa"]

        res["positive"]["cohen_kappa_ci"] = boot_ci(pos_kappa, ov_cases, rng)
        diffs = [score(v, r) - onc_score[r] for r in resps]
        res["mean_score_diff"] = float(np.mean(diffs))
        res["cases_lower"] = int(sum(d < 0 for d in diffs))
        res["repeats_original_fn"] = int(sum(not v[k] for k in orig_fn))
        out["raters"][label] = res

    fn_all = [k for k in orig_fn if all(not g.verdicts[l][k] for l in labels if l.split("/")[0] in ("gpt-5.4-mini", "claude-sonnet-5-5"))]
    out["original_fn_missed_by_both_cross_provider"] = len(fn_all)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "judge_vs_clinician.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"overlap: {len(ov_cases)} cases {ov_cases}, {len(overlap)} criteria "
          f"({out['n_overlap_positive']} pos / {out['n_overlap_negative']} neg); original FN on positives: {len(orig_fn)}")
    print(f"{'rater':32s} {'pos k (CI)':22s} {'pos AC1':>7s} {'neg %':>6s} {'neg AC1':>7s} {'neg k':>6s} {'dScore':>7s} {'lower':>5s} {'rptFN':>5s}")
    for l, r in out["raters"].items():
        p, n = r["positive"], r["negative"]
        print(f"{l:32s} {p['cohen_kappa']:.2f} ({p['cohen_kappa_ci'][0]:.2f}-{p['cohen_kappa_ci'][1]:.2f})      "
              f"{p['gwet_ac1']:7.2f} {n['pct_agreement']:6.2f} {n['gwet_ac1']:7.2f} {n['cohen_kappa']:6.2f} "
              f"{r['mean_score_diff']:7.3f} {r['cases_lower']:3d}/{len(resps)} {r['repeats_original_fn']:5d}")
    print(f"original FN repeated by both GPT and Sonnet: {len(fn_all)}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
