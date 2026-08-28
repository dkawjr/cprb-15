#!/usr/bin/env python3
"""Reproduce the principal CPRB-15 analyses from the released CSV files.

The primary model uses crossed random intercepts for question and rater. In
statsmodels, crossed effects are represented by placing all observations in a
single top-level group and specifying both factors as variance components.
"""

from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import statsmodels
import statsmodels.formula.api as smf


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
PRIMARY_SOURCES = ["ChatGPT", "Claude", "Gemini", "Physician"]
METRICS = ["Accuracy", "Empathy", "Helpfulness"]


def native(value):
    """Convert NumPy values recursively so that json can serialize them."""
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, list):
        return [native(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def load_data():
    items = pd.read_csv(DATA / "benchmark_items.csv")
    ratings = pd.read_csv(DATA / "benchmark_ratings.csv")
    blinding = pd.read_csv(DATA / "benchmark_blinding.csv")
    wide = (
        ratings.pivot(
            index=["question_id", "source", "rater"],
            columns="metric",
            values="score",
        )
        .dropna(subset=METRICS)
        .reset_index()
    )
    wide["Composite"] = wide[METRICS].mean(axis=1)
    item_metrics = items[
        ["question_id", "source", "word_count", "flesch_kincaid_grade"]
    ].drop_duplicates()
    wide = wide.merge(item_metrics, on=["question_id", "source"], validate="many_to_one")
    return items, ratings, blinding, wide


def validate_release(items, ratings, blinding, wide):
    checks = {
        "benchmark_items": len(items) == 75,
        "unique_questions": items["question_id"].nunique() == 15,
        "sources": set(items["source"]) == {
            "ChatGPT", "Claude", "Gemini", "DeepSeek", "Physician"
        },
        "metric_level_ratings": len(ratings) == 1260,
        "response_level_evaluations": len(wide) == 420,
        "blinding_judgments": len(blinding) == 105,
        "primary_response_level_evaluations": len(
            wide[wide["source"].isin(PRIMARY_SOURCES)]
        ) == 399,
        "rating_range": ratings["score"].between(1, 5).all(),
        "blinding_binary": blinding["correctly_identified_physician"].isin([0, 1]).all(),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"Release validation failed: {', '.join(failed)}")
    return checks


def crossed_model(data, outcome, include_length=False):
    columns = ["question_id", "source", "rater", outcome]
    if include_length:
        columns.append("word_count")
    d = data[columns].rename(columns={outcome: "score"}).copy()
    d["question_id"] = d["question_id"].astype(str)
    d["all_observations"] = 1
    rhs = "C(source, Treatment('Physician'))"
    if include_length:
        d["word_count_100"] = d["word_count"] / 100.0
        rhs += " + word_count_100"
    model = smf.mixedlm(
        f"score ~ {rhs}",
        d,
        groups=d["all_observations"],
        vc_formula={
            "question": "0 + C(question_id)",
            "rater": "0 + C(rater)",
        },
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = model.fit(reml=True, method="lbfgs")
    ci = fitted.conf_int()
    estimates = {}
    for name in fitted.params.index:
        if name.startswith("C(source"):
            source = name.split("T.")[1].rstrip("]")
            estimates[source] = {
                "estimate": fitted.params[name],
                "ci_low": ci.loc[name, 0],
                "ci_high": ci.loc[name, 1],
                "p_value": fitted.pvalues[name],
            }
    extra = {}
    if include_length:
        extra["word_count_per_100"] = {
            "estimate": fitted.params["word_count_100"],
            "ci_low": ci.loc["word_count_100", 0],
            "ci_high": ci.loc["word_count_100", 1],
            "p_value": fitted.pvalues["word_count_100"],
        }
    return {
        "converged": bool(fitted.converged),
        "estimates_vs_physician": estimates,
        "additional_terms": extra,
        "variance_components": {
            name: fitted.params[name]
            for name in fitted.params.index
            if name.endswith(" Var")
        },
        "warnings": sorted({str(w.message) for w in caught}),
    }


def fixed_effects_sensitivity(data):
    d = data.copy()
    model = smf.ols(
        "Composite ~ C(source, Treatment('Physician')) + C(question_id) + C(rater)",
        data=d,
    ).fit(cov_type="HC3")
    ci = model.conf_int()
    estimates = {}
    for name in model.params.index:
        if name.startswith("C(source"):
            source = name.split("T.")[1].rstrip("]")
            estimates[source] = {
                "estimate": model.params[name],
                "ci_low": ci.loc[name, 0],
                "ci_high": ci.loc[name, 1],
                "p_value": model.pvalues[name],
            }
    return {"covariance": "HC3", "estimates_vs_physician": estimates}


def reliability_summary(wide):
    matrix = wide.pivot_table(
        index=["question_id", "source"], columns="rater", values="Composite"
    )
    pairs = []
    for i, rater_a in enumerate(matrix.columns):
        for rater_b in matrix.columns[i + 1 :]:
            overlap = matrix[[rater_a, rater_b]].dropna()
            if len(overlap) < 5:
                continue
            if overlap[rater_a].nunique() < 2 or overlap[rater_b].nunique() < 2:
                continue
            rho, p_value = stats.spearmanr(overlap[rater_a], overlap[rater_b])
            pairs.append(
                {
                    "rater_a": rater_a,
                    "rater_b": rater_b,
                    "n_overlap": len(overlap),
                    "spearman_rho": rho,
                    "p_value": p_value,
                }
            )
    values = [p["spearman_rho"] for p in pairs if np.isfinite(p["spearman_rho"])]
    return {
        "pair_count": len(values),
        "mean_pairwise_spearman": np.mean(values),
        "range": [np.min(values), np.max(values)],
        "pairs": pairs,
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    items, ratings, blinding, wide = load_data()
    validation = validate_release(items, ratings, blinding, wide)
    primary = wide[wide["source"].isin(PRIMARY_SOURCES)].copy()

    primary_models = {
        outcome: crossed_model(primary, outcome)
        for outcome in ["Composite", *METRICS]
    }
    length_adjusted = crossed_model(primary, "Composite", include_length=True)
    fixed_effects = fixed_effects_sensitivity(primary)

    source_descriptives = {}
    for source, group in wide.groupby("source"):
        source_descriptives[source] = {
            outcome: {
                "mean": group[outcome].mean(),
                "sd": group[outcome].std(ddof=1),
                "n": group[outcome].notna().sum(),
            }
            for outcome in ["Composite", *METRICS]
        }

    kruskal_wallis = {}
    for outcome in ["Composite", *METRICS]:
        groups = [g[outcome].dropna() for _, g in wide.groupby("source")]
        test = stats.kruskal(*groups)
        kruskal_wallis[outcome] = {
            "statistic": test.statistic,
            "p_value": test.pvalue,
        }

    metric_rows = ratings[ratings["source"].isin(["ChatGPT", "Claude", "Gemini"])]
    adequacy = {}
    for source, group in metric_rows.groupby("source"):
        adequacy[source] = {
            "n_ratings": len(group),
            "at_least_3_percent": 100 * (group["score"] >= 3).mean(),
            "at_least_4_percent": 100 * (group["score"] >= 4).mean(),
        }

    response_means = (
        primary.groupby(["question_id", "source"], as_index=False)
        .agg(
            mean_composite=("Composite", "mean"),
            flesch_kincaid_grade=("flesch_kincaid_grade", "first"),
        )
    )
    readability = stats.pearsonr(
        response_means["flesch_kincaid_grade"], response_means["mean_composite"]
    )

    correct = int(blinding["correctly_identified_physician"].sum())
    n_blinding = len(blinding)
    blinding_test = stats.binomtest(correct, n_blinding, 0.20)
    blinding_ci = blinding_test.proportion_ci(confidence_level=0.95)

    output = {
        "release": "CPRB-15 v1.0.0",
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
        },
        "validation": validation,
        "primary_crossed_mixed_models": primary_models,
        "length_adjusted_crossed_mixed_model": length_adjusted,
        "fixed_effects_hc3_sensitivity": fixed_effects,
        "source_descriptives": source_descriptives,
        "kruskal_wallis": kruskal_wallis,
        "adequacy_thresholds": adequacy,
        "readability_association": {
            "n_responses": len(response_means),
            "pearson_r": readability.statistic,
            "p_value": readability.pvalue,
        },
        "blinding": {
            "correct": correct,
            "n": n_blinding,
            "percent": 100 * correct / n_blinding,
            "chance_probability": 0.20,
            "exact_p_value": blinding_test.pvalue,
            "exact_ci_low": blinding_ci.low,
            "exact_ci_high": blinding_ci.high,
        },
        "reliability": reliability_summary(wide),
    }
    path = RESULTS / "analysis_results.json"
    path.write_text(json.dumps(native(output), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    composite = output["primary_crossed_mixed_models"]["Composite"]
    print("Primary crossed mixed model, composite score:")
    for source, estimate in composite["estimates_vs_physician"].items():
        print(
            f"  {source:8s} {estimate['estimate']:+.4f} "
            f"[{estimate['ci_low']:+.4f}, {estimate['ci_high']:+.4f}], "
            f"p={estimate['p_value']:.4g}"
        )
    print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
