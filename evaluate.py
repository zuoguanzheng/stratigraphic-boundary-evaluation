"""Build paired-boundary ledgers from frozen sample-level stratigraphic outputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from interface_events import extract_interfaces, match_interfaces

KEYS = ["well", "seed", "md", "reference"]
SUMMARY_KEYS = ["well", "seed", "model"]
LENGTH_THRESHOLDS = (0.375, 0.5, 0.625, 0.75)


def _index(events):
    index = defaultdict(list)
    for i, event in enumerate(events):
        index[event.run, event.from_layer, event.to_layer].append(i)
    return index


def _candidates(event, index):
    return index.get((event.run, event.from_layer, event.to_layer), ())


def _adjacent(events, index):
    for i, (upper, lower) in enumerate(zip(events, events[1:])):
        if (upper.run == lower.run and upper.to_layer == lower.from_layer
                and upper.to_layer == upper.from_layer + 1 and lower.to_layer == lower.from_layer + 1
                and len(_candidates(upper, index)) == len(_candidates(lower, index)) == 1):
            yield i, i + 1


def _geometry(upper, lower, u, v):
    length = lower - upper
    predicted = v - u
    overlap = max(0.0, min(lower, v) - max(upper, u))
    return {
        "predicted_length": predicted,
        "length_error": predicted - length,
        "absolute_length_error": abs(predicted - length),
        "centre_error": ((u - upper) + (v - lower)) / 2,
        "iou": overlap / (length + predicted - overlap),
    }


def _case(frame, models, layer_count, endpoint_tolerance, max_gap):
    reference = frame.reference.to_numpy()
    md = frame.md.to_numpy()
    intervals, contacts, counts = [], [], []
    for model in models:
        truth, prediction, coverage = extract_interfaces(md, reference, frame[model].to_numpy(), layer_count, max_gap)
        hits = {i for i, _, _ in match_interfaces(truth, prediction, endpoint_tolerance)}
        counts.append(dict(model=model, true=len(truth), predicted=len(prediction), tp=len(hits), **coverage))
        truth_index, pred_index = _index(truth), _index(prediction)
        interval_pairs = list(_adjacent(truth, truth_index))
        pred_pairs = set(_adjacent(prediction, pred_index))
        eligible_targets = defaultdict(dict)
        for i, j in interval_pairs:
            upper, lower = truth[i], truth[j]
            p, q = _candidates(upper, pred_index), _candidates(lower, pred_index)
            p_md = prediction[p[0]].depth if len(p) == 1 else None
            q_md = prediction[q[0]].depth if len(q) == 1 else None
            if not p or not q:
                status = "endpoint_missing"
            elif len(p) != 1 or len(q) != 1:
                status = "endpoint_ambiguous"
            elif (p[0], q[0]) not in pred_pairs:
                status = "predicted_endpoints_not_consecutive"
            else:
                status = "reconstructed"
            row = dict(model=model, layer=upper.to_layer, run=upper.run, upper_row=upper.row, lower_row=lower.row,
                       upper_reference_md=upper.depth, lower_reference_md=lower.depth,
                       reference_md_length=lower.depth - upper.depth, upper_predicted_md=p_md, lower_predicted_md=q_md,
                       upper_error=None if p_md is None else p_md - upper.depth,
                       lower_error=None if q_md is None else q_md - lower.depth,
                       upper_hit=i in hits, lower_hit=j in hits, reconstruction_status=status,
                       rebuilt=status == "reconstructed")
            metrics = (_geometry(upper.depth, lower.depth, p_md, q_md) if row["rebuilt"] else
                       dict.fromkeys(("predicted_length", "length_error", "absolute_length_error", "centre_error", "iou")))
            row.update(metrics)
            eligible_targets[i]["below"] = (row["absolute_length_error"], j in hits)
            eligible_targets[j]["above"] = (row["absolute_length_error"], i in hits)
            intervals.append(row)
        for i, target in enumerate(truth):
            if target.to_layer != target.from_layer + 1:
                continue
            matches = _candidates(target, pred_index)
            unique = len(matches) == len(_candidates(target, truth_index)) == 1
            side_data = eligible_targets.get(i, {})
            possible = {"above": target.from_layer > 0, "below": target.to_layer < layer_count - 1}
            sides = {s: side_data.get(s, (None, None)) for s in possible}
            contacts.append(dict(
                model=model, run=target.run, row=target.row, horizon=target.from_layer,
                reference_md=target.depth,
                signed_error=prediction[matches[0]].depth - target.depth if unique else None,
                target_hit=i in hits, reference_geometry_complete=len(side_data) == sum(possible.values()),
                predicted_geometry_complete=sum(e is not None for e, _ in sides.values()) == sum(possible.values()),
                above_length_error=sides["above"][0], below_length_error=sides["below"][0],
                above_hit=sides["above"][1], below_hit=sides["below"][1],
            ))
    return intervals, contacts, counts


def score_samples(frame, models, layer_count, *, endpoint_tolerance=0.5, max_gap=0.5):
    """Return interval, named-target and well–seed count ledgers as DataFrames."""
    models = list(models)
    identifiers = [*KEYS, *models]
    if (not models or len(set(identifiers)) != len(identifiers) or not frame.columns.is_unique
            or not set(identifiers) <= set(frame) or frame.empty or frame[identifiers].isna().any().any()):
        raise ValueError("Provide nonempty, complete well, seed, md, reference and distinct prediction columns.")
    if frame.duplicated(["well", "seed", "md"]).any():
        raise ValueError("Measured depth must be unique within each well and seed.")
    if not math.isfinite(endpoint_tolerance) or endpoint_tolerance <= 0:
        raise ValueError("Endpoint tolerance must be positive and finite.")
    tables = ([], [], [])
    for (well, seed), group in frame.groupby(["well", "seed"], sort=False):
        ledger = _case(group.sort_values("md", kind="stable"), models, layer_count, endpoint_tolerance, max_gap)
        for table, entries in zip(tables, ledger, strict=True):
            table.extend(dict(well=well, seed=seed, **row) for row in entries)
    intervals, contacts, counts = (pd.DataFrame(table) for table in tables)
    if not intervals.empty:
        groups = intervals.groupby(["well", "seed", "upper_row", "lower_row"], sort=False)
        intervals["two_hits"] = intervals.rebuilt & intervals.upper_hit & intervals.lower_hit
        intervals["common_rebuilt"] = groups.rebuilt.transform("all")
        intervals["common_two_hits"] = groups.two_hits.transform("all")
    return intervals, contacts, counts


def _rates(tp, true, predicted):
    return dict(precision=tp / predicted if predicted else 0, recall=tp / true if true else 0,
                f1=2 * tp / (predicted + true) if predicted + true else 0)


def _interval_stats(rows, length_threshold):
    n = len(rows)
    exceed = int(rows.absolute_length_error.gt(length_threshold).sum()) if n else 0
    return dict(records=n, wells=int(rows.well.nunique()) if n else 0, exceedances=exceed,
                rate=exceed / n if n else None,
                mean_absolute_length_error=float(rows.absolute_length_error.mean()) if n else None,
                median_absolute_length_error=float(rows.absolute_length_error.median()) if n else None)


def summarize(intervals, contacts, counts, *, length_threshold=0.5):
    """Summarize seed-pooled scores, denominator flow, and conditional length errors."""
    if not math.isfinite(length_threshold) or length_threshold < 0:
        raise ValueError("Length threshold must be nonnegative and finite.")
    result = {"length_threshold_m": length_threshold, "models": {}}
    group_keys = ["well", "seed", "upper_row", "lower_row"]
    for model, model_counts in counts.groupby("model", sort=False):
        pooled = model_counts.groupby("seed")[["tp", "true", "predicted"]].sum()
        metrics = [_rates(int(x.tp), int(x.true), int(x.predicted)) for x in pooled.itertuples()]
        output = {"boundary_scores": {k: float(np.mean([r[k] for r in metrics])) for k in metrics[0]},
                  "per_seed_counts": pooled.reset_index().to_dict("records")}
        if not intervals.empty:
            rows = intervals.loc[intervals.model.eq(model)]
            common = rows.loc[rows.common_rebuilt]
            strict = rows.loc[rows.common_two_hits]
            output["reconstructed"] = int(rows.rebuilt.sum())
            output["own_two_hits"] = int(rows.two_hits.sum())
            output["conditional_on_common_reconstruction"] = {
                str(n): _interval_stats(common.loc[common.upper_hit.astype(int) + common.lower_hit.astype(int) == n],
                                        length_threshold) for n in (0, 1, 2)
            }
            output["on_common_two_hits"] = _interval_stats(strict, length_threshold)
            output["common_two_hit_thresholds"] = {
                str(t): _interval_stats(strict, t) for t in LENGTH_THRESHOLDS
            }
        if not contacts.empty:
            targets = contacts.loc[contacts.model.eq(model)]
            eligible = targets.reference_geometry_complete
            passes = (eligible & targets.predicted_geometry_complete & targets.target_hit
                      & targets.above_length_error.fillna(0).le(length_threshold)
                      & targets.below_length_error.fillna(0).le(length_threshold))
            output["joint_target_success"] = dict(reference_defined=int(eligible.sum()), successes=int(passes.sum()))
            above = targets.target_hit & targets.above_length_error.gt(length_threshold)
            below = targets.target_hit & targets.below_length_error.gt(length_threshold)
            hit_side = (above & targets.above_hit.eq(True)) | (below & targets.below_hit.eq(True))
            missed_side = (above & targets.above_hit.eq(False)) | (below & targets.below_hit.eq(False))
            output["target_exceedance_decomposition"] = {
                "only_hit_neighbours": int((hit_side & ~missed_side).sum()),
                "only_missed_neighbours": int((missed_side & ~hit_side).sum()),
                "mixed_neighbours": int((hit_side & missed_side).sum()),
            }
        result["models"][model] = output
    result["interval_denominators"] = dict.fromkeys(
        ("reference_records", "common_reconstructed_records", "common_two_hit_records"), 0)
    if not intervals.empty:
        once = intervals.drop_duplicates(group_keys)
        result["interval_denominators"] = dict(reference_records=len(once),
            common_reconstructed_records=int(once.common_rebuilt.sum()),
            common_two_hit_records=int(once.common_two_hits.sum()))
    return result


def stratified_intervals(intervals):
    """Use all reference lengths to set quartiles before measuring conditional errors."""
    if intervals.empty:
        return pd.DataFrame()
    id_fields = ["well", "seed", "upper_row", "lower_row"]
    unique = intervals.drop_duplicates(id_fields)
    group = ["Q1", "Q2", "Q3", "Q4"]
    cuts = unique.reference_md_length.quantile([.25, .5, .75]).to_numpy()
    bins = np.searchsorted(cuts, intervals.reference_md_length.to_numpy(), side="left")
    frame = intervals.assign(length_quartile=np.asarray(group)[bins])
    result = []
    for field in ("layer", "length_quartile"):
        for (model, key), rows in frame.groupby(["model", field]):
            support = rows.loc[rows.common_two_hits]
            for t in LENGTH_THRESHOLDS:
                result.append(dict(model=model, grouping=field, group=key, threshold=t,
                    reference_records=len(rows), reference_wells=rows.well.nunique(),
                    common_reconstructed_records=int(rows.common_rebuilt.sum()),
                    **_interval_stats(support, t)))
    return pd.DataFrame(result)


def signed_error_pairs(contacts):
    """Build common uniquely aligned pairs within visible runs, even across nonconsecutive predictions."""
    if contacts.empty:
        return pd.DataFrame()
    ids = ["well", "seed", "run", "row"]
    common = contacts.groupby(ids).signed_error.transform("count").eq(contacts.model.nunique())
    keys = ["model", "well", "seed", "run"]
    columns = [*keys, "horizon", "signed_error", "reference_md"]
    shared = contacts.loc[common, columns]
    pairs = shared.merge(shared, on=keys, suffixes=("_upper", "_lower"))
    pairs = pairs.loc[pairs.horizon_upper.lt(pairs.horizon_lower)].copy()
    pairs["md_separation"] = pairs.reference_md_lower - pairs.reference_md_upper
    return pairs.rename(columns={"horizon_upper": "upper_layer", "horizon_lower": "lower_layer",
                                  "signed_error_upper": "upper_error", "signed_error_lower": "lower_error"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV containing model predictions on a shared measured-depth grid")
    parser.add_argument("--models", nargs="+", required=True, help="Prediction column names")
    parser.add_argument("--layer-count", type=int, required=True)
    parser.add_argument("--endpoint-tolerance", type=float, default=0.5)
    parser.add_argument("--length-threshold", type=float, default=0.5)
    parser.add_argument("--max-gap", type=float, default=0.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    frame = pd.read_csv(args.input, dtype={"well": str})
    intervals, contacts, counts = score_samples(frame, args.models, args.layer_count,
                                                endpoint_tolerance=args.endpoint_tolerance, max_gap=args.max_gap)
    report = summarize(intervals, contacts, counts, length_threshold=args.length_threshold)
    args.out.mkdir(parents=True, exist_ok=True)
    fields = ("intervals", "targets", "boundary_counts", "stratified_intervals")
    for name, table in zip(fields, (intervals, contacts, counts, stratified_intervals(intervals)), strict=True):
        table.to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["interval_denominators"]))


if __name__ == "__main__":
    main()
