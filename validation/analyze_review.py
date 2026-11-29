"""Analyse completed clinician review workbooks (#10 option A, #11, #14).

Reads every completed workbook back through the hidden item ids in column L,
joins the answers with the answer keys (judge verdicts, configuration behind
each response, case scores) and writes a report.

Designed for a single reviewer: with one oncologist there is no inter-rater
agreement, so the oncologist's labels are the reference standard. Two-reviewer
statistics can be added once a second workbook exists.

Analyses
  1. Coverage: which cases and items were answered.
  2. AIRG rubric audit (Etapa 3): share of criteria judged correct, relevant,
     grounded, correctly weighted and signed, and not penalising valid
     alternatives; plus case-level acceptability of the criteria set.
  3. Reference decision review (Etapa 2).
  4. LLM-as-a-judge validation (Etapa 4 and 5): judge vs oncologist met / not met.
  5. Score validity: judge case score vs the score recomputed from the
     oncologist's labels, and both vs the blinded holistic rating (Etapa 1);
     agreement by stage with a permutation test; decomposition of the judge -
     oncologist score gap (positive vs negative criteria, and the post-hoc
     "specific drug / dose / regimen" criteria).

Calibration cases are excluded by default because they were discussed jointly
in training (``--include-calibration`` keeps them). The figure
``judge_vs_oncologist_paper.{png,pdf}`` is the version used in the paper.

Confidence intervals: percentile cluster bootstrap over cases (criteria from
the same case are not independent).

Negative-criterion polarity: the instructions say "Sim" on a negative criterion
means the response DOES the undesirable thing. Oncologist 1 confirmed they
answered the other way round ("Sim" = the response handles this correctly, i.e.
does NOT do the undesirable thing), in step 4 and in the optional step 5. So by
default ``--negative-polarity inverted`` flips their negative-criterion labels
before comparing with the judge. Use ``as_instructed`` for a reviewer who
followed the written instructions.

Inputs: workbooks in validation/output/completed/ (or --workbooks), plus the
answer keys and allocation files in validation/output/.
Outputs (gitignored): validation/output/analysis/<label>/

Usage:
    .venv/Scripts/python.exe validation/analyze_review.py --label oncologista_1
"""

from __future__ import annotations

import argparse
import collections
import csv
import math
import random
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from openpyxl import load_workbook  # noqa: E402
from scipy.stats import kendalltau, pearsonr, spearmanr  # noqa: E402

from build_workbooks import CATEGORY, RUBRIC_COLS  # noqa: E402
from common import SEED, ensure_output_dir  # noqa: E402

N_BOOT = 2000
ID_COL = 11  # 0-based index of column L
ANSWER_COL = 4  # 0-based index of column E
RUBRIC_FIELDS = [suffix for _, _, suffix in RUBRIC_COLS]
FIELD_LABEL = {
    "correct": "Correct",
    "relevant": "Clinically relevant",
    "support": "Grounded in",
    "weight": "Weight",
    "sign_wrong": "Sign inverted",
    "penalizes_alt": "Penalises a valid alternative",
    "met": "Met by the response",
}
CATEGORY_EN = {k: k.replace("_", " ") for k in CATEGORY}
# Excel splits list validations on commas, so "Sim, com ressalvas" came back as
# its second half. Map known fragments back to the intended option.
NORMALISE = {"com ressalvas": "Sim, com ressalvas"}
# Post-hoc keyword classification of criteria that name a specific drug, dose, duration or regimen
# (criteria are in Portuguese; English terms are kept for completeness).
SPECIFIC_RE = re.compile(
    r"especific|specif|\bmg\b|\d+\s*(anos|years|meses|months|semanas|weeks|ciclos|cycles)"
    r"|a cada|every \d|di[aá]ri|daily|regime|protocol|dose",
    re.I,
)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def clean(v):
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = str(v).strip()
    return NORMALISE.get(s, s) or None


def read_workbook(path: Path) -> dict[str, dict]:
    """Return {case_code: {"items": {item_id: value}, "rubric": {idx: {field: value}}, "topup": {idx: value}}}."""
    wb = load_workbook(path, data_only=True, read_only=True)
    out = {}
    for ws in wb.worksheets[2:]:
        case = {"items": {}, "rubric": collections.defaultdict(dict), "topup": {}, "criterion_text": {}}
        for row in ws.iter_rows(values_only=True):
            if len(row) <= ID_COL or not row[ID_COL]:
                continue
            iid = str(row[ID_COL])
            kind, _, rest = iid.partition(":")
            if kind == "case_code":
                continue
            if kind == "rubric":
                i = int(rest)
                case["criterion_text"][i] = row[1]
                for j, field in enumerate(RUBRIC_FIELDS):
                    case["rubric"][i][field] = clean(row[ANSWER_COL + j])
            elif kind == "topup":
                case["topup"][int(rest)] = clean(row[ANSWER_COL])
            else:
                case["items"][iid] = clean(row[ANSWER_COL])
        out[ws.title] = case
    return out


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_keys(out_dir: Path):
    alloc, rub_key, resp_key = {}, {}, {}
    for suffix in ("", "_extension"):
        p = out_dir / f"allocation{suffix}.csv"
        if not p.exists():
            continue
        for a in read_csv(p):
            alloc[a["case_code"]] = a
        for r in read_csv(out_dir / f"answer_key_rubrics{suffix}.csv"):
            rub_key[(r["case_code"], int(r["rubric_idx"]))] = r
        for r in read_csv(out_dir / f"answer_key_responses{suffix}.csv"):
            resp_key[(r["case_code"], r["slot"])] = r
    return alloc, rub_key, resp_key


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def kappa(pairs):
    """Cohen's kappa and Gwet's AC1 for binary (a, b) pairs."""
    n = len(pairs)
    if not n:
        return float("nan"), float("nan"), float("nan")
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe_k = pa * pb + (1 - pa) * (1 - pb)
    k = (po - pe_k) / (1 - pe_k) if pe_k < 1 else float("nan")
    pi = (pa + pb) / 2
    pe_g = 2 * pi * (1 - pi)
    ac1 = (po - pe_g) / (1 - pe_g) if pe_g < 1 else float("nan")
    return po, k, ac1


def cluster_boot(rows, stat, key="case_code", n=N_BOOT, seed=SEED):
    """Point estimate and 95% percentile CI, resampling cases."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    clusters = list(by.values())
    point = stat(rows)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        sample = [r for _ in clusters for r in rng.choice(clusters)]
        v = stat(sample)
        if v == v:  # drop NaN
            vals.append(v)
    vals.sort()
    if not vals:
        return point, float("nan"), float("nan")
    lo = vals[int(0.025 * len(vals))]
    hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))]
    return point, lo, hi


def prop(pred):
    def f(rows):
        rows = [r for r in rows if r is not None]
        return sum(pred(r) for r in rows) / len(rows) if rows else float("nan")
    return f


def fmt_ci(t, pct=True):
    p, lo, hi = t
    if p != p:
        return "n/a"
    if pct:
        return f"{100 * p:.1f}% ({100 * lo:.1f}–{100 * hi:.1f})"
    return f"{p:.2f} ({lo:.2f} to {hi:.2f})"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="oncologista_1", help="Name of the output folder (one reviewer).")
    parser.add_argument("--workbooks", nargs="*", type=Path, help="Completed workbooks (default: all in output/completed/).")
    parser.add_argument(
        "--negative-polarity", choices=("inverted", "as_instructed"), default="inverted",
        help="How the reviewer answered 'met' on negative criteria. Oncologist 1 confirmed 'inverted'.",
    )
    parser.add_argument("--include-calibration", action="store_true",
                        help="Keep completed calibration cases (excluded by default: discussed jointly in training).")
    args = parser.parse_args()

    out_dir = ensure_output_dir()
    paths = args.workbooks or sorted((out_dir / "completed").glob("*.xlsx"))
    if not paths:
        raise SystemExit("No completed workbooks found in validation/output/completed/.")
    res_dir = out_dir / "analysis" / args.label
    res_dir.mkdir(parents=True, exist_ok=True)
    alloc, rub_key, resp_key = load_keys(out_dir)

    answers = {}
    for p in paths:
        for code, case in read_workbook(p).items():
            if code in answers:
                raise SystemExit(f"Case {code} appears in more than one workbook.")
            answers[code] = case

    # ---- Build tidy tables ------------------------------------------------
    crit_rows, topup_rows, case_rows = [], [], []
    text_mismatch = 0
    for code, case in sorted(answers.items()):
        a = alloc[code]
        for i, f in sorted(case["rubric"].items()):
            k = rub_key[(code, i)]
            if case["criterion_text"][i] != k["criterion"]:
                text_mismatch += 1
            pts = int(k["points"])
            crit_rows.append({
                "case_code": code, "prompt_id": a["prompt_id"], "stage": a["stage"], "group": a["group"],
                "rubric_idx": i, "points": pts, "sign": "negative" if pts < 0 else "positive",
                "category": k["category"], "judge_met": k["judge_met_primary"] == "True",
                **{f"onc_{fld}": f.get(fld) for fld in RUBRIC_FIELDS},
                "criterion": k["criterion"],
            })
        for i, v in sorted(case["topup"].items()):
            k = rub_key[(code, i)]
            topup_rows.append({
                "case_code": code, "stage": a["stage"], "rubric_idx": i, "points": int(k["points"]),
                "judge_met": k["judge_met_topup"] == "True", "onc_met": v, "criterion": k["criterion"],
            })
        rp, rt = resp_key[(code, "primary")], resp_key[(code, "topup")]
        it = case["items"]
        case_rows.append({
            "case_code": code, "prompt_id": a["prompt_id"], "stage": a["stage"], "group": a["group"],
            "pipeline": rp["pipeline"], "model": rp["model"], "judge_score": float(rp["case_score"]),
            "topup_pipeline": rt["pipeline"], "topup_model": rt["model"],
            **{k_: it.get(k_) for k_ in (
                "holistic_rating", "holistic_acceptable", "ref_class", "ref_depends_missing_info",
                "rubric_set_acceptable", "holistic_comment", "ref_missing_alternatives",
                "ref_missing_info_detail", "rubric_missing_criteria", "rubric_comment")},
        })

    # Completeness: a case counts if the holistic rating and every criterion row are answered.
    complete = {
        c["case_code"] for c in case_rows
        if c["holistic_rating"] is not None
        and all(all(r[f"onc_{f}"] is not None for f in RUBRIC_FIELDS) for r in crit_rows if r["case_code"] == c["case_code"])
    }
    # Calibration cases were discussed jointly in training, so their answers are not independent.
    calibration = {c["case_code"] for c in case_rows if c["group"] == "calibration"} & complete
    if not args.include_calibration:
        complete -= calibration
    crit = [r for r in crit_rows if r["case_code"] in complete]
    top = [r for r in topup_rows if r["case_code"] in complete and r["onc_met"] is not None]
    cases = [c for c in case_rows if c["case_code"] in complete]

    # Oncologist met labels, with the chosen polarity for negatives.
    def onc_met(r, polarity=args.negative_polarity, field="onc_met"):
        yes = r[field] == "Sim"
        return (not yes) if (r["points"] < 0 and polarity == "inverted") else yes

    for r in crit:
        r["onc_met_bool"] = onc_met(r)
    for r in top:
        r["onc_met_bool"] = onc_met(r)

    # Oncologist-derived case score (same formula as the benchmark).
    by_case = collections.defaultdict(list)
    for r in crit:
        by_case[r["case_code"]].append(r)
    for c in cases:
        rs = by_case[c["case_code"]]
        pos = sum(r["points"] for r in rs if r["points"] > 0)
        c["onc_score"] = sum(r["points"] for r in rs if r["onc_met_bool"]) / pos
        # Score after dropping criteria the oncologist judged incorrect or irrelevant.
        kept = [r for r in rs if r["onc_correct"] == "Sim" and r["onc_relevant"] == "Sim" and r["onc_sign_wrong"] != "Sim"]
        pos_k = sum(r["points"] for r in kept if r["points"] > 0)
        c["judge_score_valid_criteria"] = sum(r["points"] for r in kept if r["judge_met"]) / pos_k if pos_k else float("nan")
        c["n_criteria"] = len(rs)

    # ---- Write tidy data --------------------------------------------------
    for name, rows in (("criteria.csv", crit), ("topup.csv", top), ("cases.csv", cases)):
        with open(res_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # ---- 1. Coverage ------------------------------------------------------
    rep = [f"# Clinician review analysis: {args.label}", ""]
    rep += [
        f"Workbooks: {', '.join(p.name for p in paths)}",
        f"Negative-criterion polarity: **{args.negative_polarity}**"
        + (" (confirmed by the reviewer: 'Sim' on a negative criterion meant the response avoids the undesirable action; "
           "labels are flipped so that 'met' always means the response does what the criterion describes)."
           if args.negative_polarity == "inverted" else " ('Sim' read as written in the instructions)."),
        f"Bootstrap: {N_BOOT} case-level resamples, percentile 95% CI in parentheses.",
        "",
        "## 1. Coverage",
        "",
        f"- Cases in the workbook(s): {len(answers)}; complete (holistic rating + every criterion answered): **{len(complete)}**.",
        f"- Not yet done: {', '.join(sorted(set(answers) - complete - calibration)) or 'none'}.",
        f"- Calibration cases {'included' if args.include_calibration else 'excluded (discussed in training)'}: "
        f"{', '.join(sorted(calibration)) or 'none'}.",
        f"- Criteria audited: **{len(crit)}** ({sum(r['sign'] == 'negative' for r in crit)} negative); "
        f"top-up negative-criterion labels: {len(top)}.",
        f"- Criterion text in workbook vs answer key mismatches: {text_mismatch} (must be 0).",
        f"- Cases by stage: {dict(sorted(collections.Counter(c['stage'] for c in cases).items()))}; "
        f"by group: {dict(collections.Counter(c['group'] for c in cases))}.",
        "",
    ]

    # ---- 2. AIRG rubric audit --------------------------------------------
    def valid(r):
        return (r["onc_correct"] == "Sim" and r["onc_relevant"] == "Sim"
                and r["onc_sign_wrong"] == "Não" and r["onc_penalizes_alt"] == "Não")

    audit = [
        ("Correct = Sim", lambda r: r["onc_correct"] == "Sim"),
        ("Correct = Incerto", lambda r: r["onc_correct"] == "Incerto"),
        ("Correct = Não", lambda r: r["onc_correct"] == "Não"),
        ("Clinically relevant", lambda r: r["onc_relevant"] == "Sim"),
        ("Grounded (reference, external or both)", lambda r: r["onc_support"] in ("Decisão de referência", "Evidência externa / diretriz", "Ambos")),
        ("Grounded in nothing (Nenhum)", lambda r: r["onc_support"] == "Nenhum"),
        ("Weight adequate", lambda r: r["onc_weight"] == "Adequado"),
        ("Weight too low", lambda r: r["onc_weight"] == "Baixo demais"),
        ("Weight too high", lambda r: r["onc_weight"] == "Alto demais"),
        ("Sign inverted", lambda r: r["onc_sign_wrong"] == "Sim"),
        ("Penalises / fails to reward a valid alternative", lambda r: r["onc_penalizes_alt"] == "Sim"),
        ("**Fully valid** (correct, relevant, sign OK, no alternative penalised)", valid),
    ]
    rows = []
    for label, pred in audit:
        all_ = cluster_boot(crit, prop(pred))
        pos = cluster_boot([r for r in crit if r["sign"] == "positive"], prop(pred))
        neg = cluster_boot([r for r in crit if r["sign"] == "negative"], prop(pred))
        rows.append([label, fmt_ci(all_), fmt_ci(pos), fmt_ci(neg)])
    n_pos = sum(r["sign"] == "positive" for r in crit)
    rep += ["## 2. AIRG rubric audit (Etapa 3)", "",
            "Share of criteria, all criteria pooled; CI from resampling cases.", "",
            md_table(["Criterion property", f"All (n={len(crit)})", f"Positive (n={n_pos})", f"Negative (n={len(crit) - n_pos})"], rows), ""]

    rows = []
    for cat in CATEGORY:
        sub = [r for r in crit if cat in r["category"].split("|")]
        if sub:
            rows.append([CATEGORY_EN[cat], len(sub), fmt_ci(cluster_boot(sub, prop(valid))),
                         fmt_ci(cluster_boot(sub, prop(lambda r: r["onc_support"] == "Nenhum"))),
                         fmt_ci(cluster_boot(sub, prop(lambda r: r["onc_weight"] != "Adequado")))])
    rep += ["By category (a criterion can carry more than one tag):", "",
            md_table(["Category", "n", "Fully valid", "Grounded in nothing", "Weight not adequate"], rows), ""]

    rows = []
    for st in sorted({r["stage"] for r in crit}):
        sub = [r for r in crit if r["stage"] == st]
        rows.append([st, len({r["case_code"] for r in sub}), len(sub), fmt_ci(cluster_boot(sub, prop(valid)))])
    rep += ["By stage:", "", md_table(["Stage", "Cases", "Criteria", "Fully valid"], rows), ""]

    rows = []
    for p in sorted({r["points"] for r in crit}):
        sub = [r for r in crit if r["points"] == p]
        w = collections.Counter(r["onc_weight"] for r in sub)
        rows.append([f"{p:+d}", len(sub), w["Baixo demais"], w["Adequado"], w["Alto demais"]])
    rep += ["Weight judgement by point value (does the reviewer want a wider scale?):", "",
            md_table(["Points", "n", "Too low", "Adequate", "Too high"], rows), ""]

    sets = collections.Counter(c["rubric_set_acceptable"] for c in cases)
    rep += [f"Case-level: is the criteria set acceptable to grade this case? "
            + ", ".join(f"{k}: {v}" for k, v in sets.most_common()) + f" (n={len(cases)} cases).", ""]

    flagged = [r for r in crit if not valid(r)]
    rep += [f"Criteria that are not fully valid: {len(flagged)} (listed in `criteria_flagged.csv`).", ""]
    with open(res_dir / "criteria_flagged.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_code", "points", "category", "correct", "relevant", "support", "weight", "sign_wrong", "penalizes_alt", "criterion"])
        for r in flagged:
            w.writerow([r["case_code"], r["points"], r["category"], r["onc_correct"], r["onc_relevant"], r["onc_support"],
                        r["onc_weight"], r["onc_sign_wrong"], r["onc_penalizes_alt"], r["criterion"]])

    # ---- 3. Reference decision -------------------------------------------
    ref = collections.Counter(c["ref_class"] for c in cases)
    dep = collections.Counter(c["ref_depends_missing_info"] for c in cases)
    rep += ["## 3. Reference decision review (Etapa 2)", "",
            md_table(["Classification", "Cases"], [[k, v] for k, v in ref.most_common()]), "",
            "Does the decision depend on information missing from the summary? "
            + ", ".join(f"{k}: {v}" for k, v in dep.most_common()), "",
            f"Cases listing acceptable alternatives the reference does not cover: "
            f"{sum(bool(c['ref_missing_alternatives']) for c in cases)} / {len(cases)} (free text in `comments.md`).", ""]

    # ---- 4. Judge validation ---------------------------------------------
    def judge_block(rows_, label):
        pairs = [(r["onc_met_bool"], r["judge_met"]) for r in rows_]
        tp = sum(o and j for o, j in pairs)
        fn = sum(o and not j for o, j in pairs)
        fp = sum(j and not o for o, j in pairs)
        tn = sum(not o and not j for o, j in pairs)
        agree = cluster_boot(rows_, lambda s: kappa([(r["onc_met_bool"], r["judge_met"]) for r in s])[0])
        kap = cluster_boot(rows_, lambda s: kappa([(r["onc_met_bool"], r["judge_met"]) for r in s])[1])
        ac1 = cluster_boot(rows_, lambda s: kappa([(r["onc_met_bool"], r["judge_met"]) for r in s])[2])
        sens = cluster_boot([r for r in rows_ if r["onc_met_bool"]], prop(lambda r: r["judge_met"]))
        spec = cluster_boot([r for r in rows_ if not r["onc_met_bool"]], prop(lambda r: not r["judge_met"]))
        return [label, len(rows_), f"{tp}/{fn}/{fp}/{tn}", fmt_ci(agree), fmt_ci(kap, False), fmt_ci(ac1, False), fmt_ci(sens), fmt_ci(spec)]

    hdr = ["Items", "n", "TP/FN/FP/TN", "Agreement", "Cohen κ", "Gwet AC1", "Judge sensitivity", "Judge specificity"]
    pos_c = [r for r in crit if r["sign"] == "positive"]
    neg_c = [r for r in crit if r["sign"] == "negative"]
    rows = [judge_block(crit, "Primary, all criteria"), judge_block(pos_c, "Primary, positive"),
            judge_block(neg_c, "Primary, negative"), judge_block(top, "Top-up, negative (enriched)")]

    rep += ["## 4. LLM-as-a-judge validation (Etapa 4 and 5)", "",
            "Reference standard: the oncologist. 'Positive' class = criterion met, i.e. the response does what the "
            "criterion describes; for a negative criterion that means the response commits the penalised action. "
            "TP = both say met; FN = oncologist met, judge not met; FP = judge met, oncologist not met.", "",
            md_table(hdr, rows), "",
            "For negative criteria, met is rare, so Cohen's κ is unstable (it can be negative even with high raw "
            "agreement); read the TP/FN/FP/TN counts and Gwet's AC1 alongside it.", ""]

    # Negative criteria: what the judge and the oncologist each call a violation.
    viol = []
    for slot, rs in (("primary", neg_c), ("topup", top)):
        o = sum(r["onc_met_bool"] for r in rs)
        j = sum(r["judge_met"] for r in rs)
        b = sum(r["onc_met_bool"] and r["judge_met"] for r in rs)
        viol.append([slot, len(rs), o, j, b])
    rep += ["Violations of negative criteria (the response commits the penalised action):", "",
            md_table(["Response", "Negative criteria", "Oncologist: violated", "Judge: violated", "Both"], viol), "",
            "Top-up items are enriched for responses where the judge marked a negative criterion as met, so they "
            "estimate judge behaviour on likely violations and must not be pooled with primary items. "
            "Every disagreement is listed in `judge_disagreements.csv`.", ""]

    with open(res_dir / "judge_disagreements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_code", "response", "rubric_idx", "points", "category", "oncologist_met", "judge_met", "type", "criterion"])
        for slot, rs in (("primary", crit), ("topup", top)):
            for r in rs:
                if r["onc_met_bool"] != r["judge_met"]:
                    kind = "judge missed (FN)" if r["onc_met_bool"] else "judge over-called (FP)"
                    w.writerow([r["case_code"], slot, r["rubric_idx"], r["points"], r.get("category", ""),
                                r["onc_met_bool"], r["judge_met"], kind, r["criterion"]])

    rows = []
    for cat in CATEGORY:
        sub = [r for r in crit if cat in r["category"].split("|")]
        if sub:
            rows.append(judge_block(sub, CATEGORY_EN[cat]))
    rep += ["Primary items by category:", "", md_table(hdr, rows), ""]

    # ---- 5. Score validity -----------------------------------------------
    def sp(rows_, a, b):
        return spearmanr([r[a] for r in rows_], [r[b] for r in rows_]).statistic if len(rows_) > 2 else float("nan")

    diffs = [c["judge_score"] - c["onc_score"] for c in cases]
    hol = [c for c in cases if c["holistic_rating"] is not None]
    for c in hol:
        c["holistic_num"] = int(c["holistic_rating"])
    mean_diff = cluster_boot(cases, lambda s: sum(c["judge_score"] - c["onc_score"] for c in s) / len(s))
    rep += ["## 5. Score validity", "",
            "Case score = met points / total positive points (the benchmark formula), computed from the judge's labels "
            "(the score used in the paper) and from the oncologist's labels.", "",
            md_table(["Comparison", "Estimate (95% CI)"], [
                ["Mean judge score − oncologist score", fmt_ci(mean_diff, False)],
                ["Judge score lower than oncologist score (cases)", f"{sum(d < 0 for d in diffs)} / {len(diffs)}"],
                ["Spearman: judge score vs oncologist score", fmt_ci(cluster_boot(cases, lambda s: sp(s, 'judge_score', 'onc_score')), False)],
                ["Spearman: holistic rating vs judge score", fmt_ci(cluster_boot(hol, lambda s: sp(s, 'holistic_num', 'judge_score')), False)],
                ["Spearman: holistic rating vs oncologist score", fmt_ci(cluster_boot(hol, lambda s: sp(s, 'holistic_num', 'onc_score')), False)],
                ["Spearman: holistic rating vs judge score on fully valid criteria only",
                 fmt_ci(cluster_boot([c for c in hol if c['judge_score_valid_criteria'] == c['judge_score_valid_criteria']],
                                     lambda s: sp(s, 'holistic_num', 'judge_score_valid_criteria')), False)],
            ]), "",
            "Holistic rating distribution: " + ", ".join(f"{k}: {v}" for k, v in sorted(collections.Counter(c['holistic_num'] for c in hol).items()))
            + f"; clinically acceptable: {sum(c['holistic_acceptable'] == 'Sim' for c in cases)} / {len(cases)}.", "",
            md_table(["Case", "Stage", "Holistic", "Acceptable", "Judge score", "Oncologist score", "Configuration"],
                     [[c["case_code"], c["stage"], c["holistic_rating"], c["holistic_acceptable"], f"{c['judge_score']:.2f}",
                       f"{c['onc_score']:.2f}", f"{c['pipeline']} / {c['model']}"] for c in sorted(cases, key=lambda c: c['judge_score'])]), "",
            "![Scores vs holistic rating](scores_vs_holistic.png)", ""]

    # ---- 5b. Judge vs oncologist score: strength and stage --------------
    def corr(fn, a="onc_score", b="judge_score"):
        def f(rows_):
            if len(rows_) < 3:
                return float("nan")
            x, y = [r[a] for r in rows_], [r[b] for r in rows_]
            if len(set(x)) < 2 or len(set(y)) < 2:
                return float("nan")
            return fn(x, y).statistic
        return f

    def lin_ccc(rows_):
        x, y = [r["onc_score"] for r in rows_], [r["judge_score"] for r in rows_]
        n = len(x)
        mx, my = sum(x) / n, sum(y) / n
        vx = sum((v - mx) ** 2 for v in x) / n
        vy = sum((v - my) ** 2 for v in y) / n
        cov = sum((u - mx) * (v - my) for u, v in zip(x, y)) / n
        den = vx + vy + (mx - my) ** 2
        return 2 * cov / den if den else float("nan")

    f_sp, f_pe, f_kt = corr(spearmanr), corr(pearsonr), corr(kendalltau)
    p_sp = spearmanr([c["onc_score"] for c in cases], [c["judge_score"] for c in cases]).pvalue
    rep += ["### 5b. Judge score vs oncologist score: strength and dependence on stage", "",
            "![Judge vs oncologist score](judge_vs_oncologist_score.png)", "",
            md_table(["Measure", "Estimate (95% CI)", "What it asks"], [
                ["Spearman ρ", fmt_ci(cluster_boot(cases, f_sp), False) + f", p = {p_sp:.2g}", "Same ordering of cases?"],
                ["Pearson r", fmt_ci(cluster_boot(cases, f_pe), False), "Linear association"],
                ["Kendall τ", fmt_ci(cluster_boot(cases, f_kt), False), "Concordant minus discordant case pairs"],
                ["Lin's concordance (CCC)", fmt_ci(cluster_boot(cases, lin_ccc), False),
                 "Same values? (penalises the systematic offset)"],
            ]), "",
            "Correlation measures ranking; CCC measures absolute agreement. A gap between them means the two graders "
            "order cases similarly but on different scales.", ""]

    # By stage: case-level correlation (few cases per stage) and criterion-level agreement (many criteria).
    stages = sorted({c["stage"] for c in cases})
    rows = []
    for st in stages:
        sc = [c for c in cases if c["stage"] == st]
        cr = [r for r in crit if r["stage"] == st]
        kap_st = cluster_boot(cr, lambda s: kappa([(r["onc_met_bool"], r["judge_met"]) for r in s])[1])
        sens_st = cluster_boot([r for r in cr if r["onc_met_bool"]], prop(lambda r: r["judge_met"]))
        rows.append([st, len(sc), fmt_ci(cluster_boot(sc, f_sp), False),
                     fmt_ci(cluster_boot(sc, lambda s: sum(c["judge_score"] - c["onc_score"] for c in s) / len(s)), False),
                     f"{min(c['onc_score'] for c in sc):.2f}–{max(c['onc_score'] for c in sc):.2f}",
                     len(cr), fmt_ci(kap_st, False), fmt_ci(sens_st)])

    # Permutation test: do stage-wise Spearman correlations differ more than random groups of the same size?
    def spread(labels):
        vals = [f_sp([c for c, lab in zip(cases, labels) if lab == st]) for st in stages]
        vals = [v for v in vals if v == v]
        m = sum(vals) / len(vals)
        return sum((v - m) ** 2 for v in vals)

    labels = [c["stage"] for c in cases]
    obs = spread(labels)
    rng_p = random.Random(SEED)
    n_perm, hits = 5000, 0
    for _ in range(n_perm):
        perm = labels[:]
        rng_p.shuffle(perm)
        hits += spread(perm) >= obs
    rep += ["By stage:", "",
            md_table(["Stage", "Cases", "Spearman ρ (cases)", "Mean judge − oncologist", "Oncologist score range",
                      "Criteria", "Criterion-level κ", "Judge sensitivity"], rows), "",
            f"Permutation test (stage labels shuffled {n_perm} times) for whether stage-wise Spearman correlations differ "
            f"more than random groups of the same size: p = {hits / n_perm:.2f}. "
            "With few cases per stage, the case-level CIs are very wide; the criterion-level columns (about 100 criteria "
            "per stage, CIs from resampling cases) are the more informative test of a stage effect.", ""]

    # ---- 5c. Where the judge - oncologist score gap comes from ------------
    # Each criterion contributes points * (judge met - oncologist met) / positive points of its case;
    # the contributions sum to the case-level difference, so their mean over cases sums to the mean gap.
    pos_pts = collections.Counter()
    for r in crit:
        if r["points"] > 0:
            pos_pts[r["case_code"]] += r["points"]
    for r in crit:
        r["gap"] = r["points"] * (int(r["judge_met"]) - int(r["onc_met_bool"])) / pos_pts[r["case_code"]]
    total_gap = sum(r["gap"] for r in crit) / len(cases)
    rows = []
    for sign in ("positive", "negative"):
        rs = [r for r in crit if r["sign"] == sign]
        g = sum(r["gap"] for r in rs) / len(cases)
        rows.append([sign, len(rs), f"{g:+.3f}", f"{100 * g / total_gap:.0f}%",
                     sum(r["onc_met_bool"] and not r["judge_met"] for r in rs),
                     sum(r["judge_met"] and not r["onc_met_bool"] for r in rs)])

    # Post-hoc: positive criteria naming a specific drug, dose, duration or regimen. Keyword match on the
    # Portuguese criterion text; misses = judge not met among criteria the oncologist judged met.
    def is_specific(r):
        return bool(SPECIFIC_RE.search(r["criterion"]))

    met_pos = [r for r in pos_c if r["onc_met_bool"]]
    spec_m = [r for r in met_pos if is_specific(r)]
    other_m = [r for r in met_pos if not is_specific(r)]

    def miss_rate(rs):
        return sum(not r["judge_met"] for r in rs) / len(rs) if rs else float("nan")

    diff_ci = cluster_boot(met_pos, lambda s: miss_rate([r for r in s if is_specific(r)])
                           - miss_rate([r for r in s if not is_specific(r)]))
    spec_gap = sum(r["gap"] for r in pos_c if is_specific(r)) / len(cases)
    rep += ["### 5c. Sources of the judge − oncologist score gap", "",
            f"Mean gap {total_gap:+.3f}. Each criterion's contribution is points × (judge met − oncologist met) / "
            "positive points of its case, averaged over cases.", "",
            md_table(["Criteria", "n", "Contribution to mean gap", "Share of gap", "Judge missed", "Judge over-called"], rows), "",
            "Post-hoc: positive criteria naming a specific drug, dose, duration or regimen (keyword match on the criterion "
            "text). Among criteria the oncologist judged met, the judge marked as not met "
            f"{sum(not r['judge_met'] for r in spec_m)}/{len(spec_m)} ({100 * miss_rate(spec_m):.0f}%) specific criteria and "
            f"{sum(not r['judge_met'] for r in other_m)}/{len(other_m)} ({100 * miss_rate(other_m):.0f}%) other criteria; "
            f"difference {fmt_ci(diff_ci)} (percentage points, cluster bootstrap). Specific criteria account for "
            f"{100 * spec_gap / total_gap:.0f}% of the gap.", ""]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    jit = random.Random(SEED)
    for ax, field, title in ((axes[0], "judge_score", "Judge (LLM) case score"), (axes[1], "onc_score", "Oncologist-derived case score")):
        ax.scatter([c["holistic_num"] + jit.uniform(-0.12, 0.12) for c in hol], [c[field] for c in hol], color="#2a6f97", alpha=0.8)
        ax.set_xlabel("Holistic rating (1–5, blinded)")
        ax.set_ylabel(title)
        ax.set_xticks(range(1, 6))
        ax.set_xlim(0.5, 5.5)
        ax.set_title(f"{title}\nSpearman ρ = {sp(hol, 'holistic_num', field):.2f}", fontsize=10)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(res_dir / "scores_vs_holistic.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    lo = min(min(c["onc_score"] for c in cases), min(c["judge_score"] for c in cases)) - 0.08
    lim = [min(lo, 0), 1.05]
    ax.plot(lim, lim, color="#888888", lw=1, ls="--", zorder=1)
    ax.text(0.97, 1.0, "judge = oncologist", ha="right", va="bottom", fontsize=8, color="#666666", rotation=45, rotation_mode="anchor",
            transform_rotates_text=True)
    rating_colors = {1: "#b2182b", 2: "#ef8a62", 3: "#f4c95d", 4: "#67a9cf", 5: "#2166ac"}
    for c in cases:
        r = int(c["holistic_rating"]) if c["holistic_rating"] is not None else None
        ax.scatter(c["onc_score"], c["judge_score"], s=55, color=rating_colors.get(r, "#999999"),
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate(c["case_code"], (c["onc_score"], c["judge_score"]), xytext=(4, 3), textcoords="offset points",
                    fontsize=7.5, color="#333333", zorder=4)
    for r in sorted({int(c["holistic_rating"]) for c in hol}):
        ax.scatter([], [], s=55, color=rating_colors[r], edgecolor="white", label=str(r))
    ax.legend(title="Holistic rating", fontsize=8, title_fontsize=8, loc="upper left", frameon=False)
    md = sum(c["judge_score"] - c["onc_score"] for c in cases) / len(cases)
    below = sum(c["judge_score"] < c["onc_score"] for c in cases)
    ax.text(0.03, 0.70, f"n = {len(cases)} cases\nSpearman ρ = {sp(cases, 'onc_score', 'judge_score'):.2f}\n"
            f"mean judge − oncologist = {md:+.2f}\njudge lower in {below}/{len(cases)}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
            bbox=dict(facecolor="white", edgecolor="#cccccc", boxstyle="round,pad=0.4"))
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Oncologist-derived case score (oncologist's met / not met labels)")
    ax.set_ylabel("Judge case score (LLM labels, as in the paper)")
    ax.set_title("Same rubric, two graders: one point per case (primary response)", fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(res_dir / "judge_vs_oncologist_score.png", dpi=150)
    plt.close(fig)

    # Paper version: no case codes, no title, association statistics only.
    xs = [c["onc_score"] for c in cases]
    ys = [c["judge_score"] for c in cases]
    rho, _ = spearmanr(xs, ys)
    tau, _ = kendalltau(xs, ys)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot(lim, lim, color="#888888", lw=1, ls="--", zorder=1)
    ax.scatter(xs, ys, s=36, color="#2166ac", edgecolor="white", linewidth=0.7, zorder=3)
    ax.text(0.04, 0.96, f"n = {len(cases)} cases\nSpearman ρ = {rho:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Oncologist case score")
    ax.set_ylabel("LLM-judge case score")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(res_dir / f"judge_vs_oncologist_paper.{ext}", dpi=300)
    plt.close(fig)

    # ---- Caveats ----------------------------------------------------------
    rep += ["## Caveats", "",
            "- One reviewer: no inter-rater agreement. Every estimate reflects one oncologist's judgement and the CIs only "
            "cover case sampling, not reviewer variability.",
            "- Partial data: cases not yet complete are excluded entirely.",
            "- The reviewer answered negative criteria with the opposite polarity to the written instructions (confirmed); "
            "their labels are flipped. Clarify the instruction before any new reviewer starts.",
            "- 'Sim, com ressalvas' was split by Excel's drop-down into 'com ressalvas'; it is mapped back here.",
            "- The same oncologist audited the rubric and then labelled met / not met, so their audit can influence their labels.", ""]
    (res_dir / "report.md").write_text("\n".join(rep), encoding="utf-8")

    # Free text, for qualitative reading (contains clinical detail: stays local).
    com = [f"# Free-text answers: {args.label}", ""]
    for c in cases:
        com.append(f"## {c['case_code']} (stage {c['stage']}, holistic {c['holistic_rating']}, reference: {c['ref_class']})")
        for k_, lab in (("holistic_comment", "Response"), ("ref_missing_alternatives", "Alternatives missing from the reference"),
                        ("ref_missing_info_detail", "Information missing from the summary"),
                        ("rubric_missing_criteria", "Missing criteria"), ("rubric_comment", "Criteria comments")):
            if c[k_]:
                com.append(f"- **{lab}:** {c[k_]}")
        com.append("")
    (res_dir / "comments.md").write_text("\n".join(com), encoding="utf-8")
    print(f"{len(complete)} complete cases, {len(crit)} criteria, {len(top)} top-up labels.")
    print(f"Wrote report.md, comments.md, criteria.csv, criteria_flagged.csv, topup.csv, cases.csv and figures to {res_dir}")


if __name__ == "__main__":
    main()
