"""Generate and score synthetic stratigraphic intervals on a 0.125 m MD grid."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate
from diagnostics import dependence, independence
from replay import paired_summary, propose_at_site, random_direction_control, score_proposals


MODELS = ("workflow_a", "workflow_b", "workflow_c")


def synthetic_samples():
    """Return artificial wells and folds. No field recordings enter this example."""
    md = np.arange(161) / 8
    folds = {}
    tables = []
    for i in range(8):
        well = f"SYN-{i + 1:02}"
        folds[well] = i // 4
        truth = np.asarray([2, 6, 10, 14.5]) + (i % 3) / 8
        for seed in (31, 32):
            offsets = {
                "workflow_a": [0.375, -0.375, (i % 3) / 8, 0.25],
                "workflow_b": [[0.25, -0.125, 0, 0.375][i % 4], -0.25, -0.125, 0.375],
                "workflow_c": [0.125, 0.25, -0.25, 0.75 if i == 5 else 0.25],
            }
            labels = np.searchsorted(truth, md, side="right")
            if i == 6:
                labels[(md >= 8) & (md < 8.25)] = -100
            out = {m: np.searchsorted(truth + shift, md, side="right") for m, shift in offsets.items()}
            if i == 7:
                out["workflow_a"][(md >= 4) & (md < 4.25)] = 3
            tables.append(pd.DataFrame(dict(well=well, seed=seed, md=md, reference=labels, **out)))
    return pd.concat(tables, ignore_index=True), folds


def save_diagnostics(out, intervals, contacts, folds, count):
    pairs = evaluate.signed_error_pairs(contacts)
    reports = {}
    for model in MODELS:
        selected = intervals.loc[intervals.model.eq(model) & intervals.common_two_hits]
        reports[model] = {
            "conditional_independence": independence(selected, folds, draws=count, model=model),
            "signed_error_dependence": dependence(pairs.loc[pairs.model.eq(model)], folds, draws=count),
        }
    (out / "diagnostics.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_replay(out, folds, count):
    sites, proposals = [], []
    for i, (well, fold) in enumerate(folds.items()):
        site = f"site-{i + 1:02}"
        origin = 6 + (i % 2) / 8
        donors = np.column_stack([origin + np.array([.125, .5, .625]),
                                  origin + np.array([-.5, -.25, .125])])
        depths = origin + np.r_[np.arange(-8, 0), np.arange(1, 9)] / 8
        proposals.extend(propose_at_site(site, origin, (2.125, 10.25), depths, donors))
        sites.append(dict(site_id=site, well=well, fold=fold, seed=31, horizon="1>2",
                          original_md=origin, reference_md=6.625 if i % 3 else 5.875,
                          upper_predicted_md=2.125, upper_reference_md=2.25,
                          lower_predicted_md=10.25, lower_reference_md=10.75))
    sites, proposals = pd.DataFrame(sites), pd.DataFrame(proposals)
    scored = score_proposals(sites, proposals)
    available, metrics, contrasts = paired_summary(scored, replicates=count, roster_folds=folds)
    data = {"replay_sites": sites, "replay_proposals": proposals, "replay_scored": scored,
            "replay_availability": available, "replay_metrics": metrics, "replay_contrasts": contrasts,
            "replay_random_control": random_direction_control(scored)}
    for name, frame in data.items():
        frame.to_csv(out / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo_output"))
    parser.add_argument("--draws", type=int, default=8000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    samples, folds = synthetic_samples()
    source = args.out / "synthetic_samples.csv"
    samples.to_csv(source, index=False)
    (args.out / "synthetic_folds.json").write_text(json.dumps(folds, indent=2) + "\n", encoding="utf-8")
    evaluate.main([str(source), "--models", *MODELS, "--layer-count", "5", "--out", str(args.out)])
    intervals, contacts, _ = evaluate.score_samples(samples, MODELS, 5)
    save_diagnostics(args.out, intervals, contacts, folds, args.draws)
    save_replay(args.out, folds, args.draws)


if __name__ == "__main__":
    main()
