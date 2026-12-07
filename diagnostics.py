"""Conditional endpoint benchmarks and signed-error dependence.

Inputs are scored ledgers. Every bootstrap draw resamples physical wells
within their original folds and retains all selected records from each well.
The conditional benchmark excludes the recipient's complete well cluster
from its same-layer, same-seed, same-fold donor pool.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np


def _records(rows):
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict("records")
    result = list(rows)
    if not result:
        raise ValueError("At least one scored record is required.")
    return result


def _weights(folds, draws, seed):
    if not folds or not isinstance(draws, int) or isinstance(draws, bool) or draws < 1:
        raise ValueError("Provide a well-to-fold mapping and a positive integer draws.")
    roster = list(folds)
    identifiers = {well: index for index, well in enumerate(roster)}
    groups = defaultdict(list)
    for well, fold in folds.items():
        groups[fold].append(identifiers[well])
    rng = np.random.default_rng(seed)
    weights = np.ones((draws + 1, len(roster)))
    for fold in sorted(groups, key=str):
        indices = groups[fold]
        weights[1:, indices] = rng.multinomial(
            len(indices), np.full(len(indices), 1 / len(indices)), draws
        )
    return identifiers, weights


def _summary(values):
    finite = values[1:][np.isfinite(values[1:])]
    bounds = np.quantile(finite, [.025, .975]).tolist() if len(finite) else [None, None]
    return {
        "point": float(values[0]) if np.isfinite(values[0]) else None,
        "ci_low": bounds[0],
        "ci_high": bounds[1],
        "finite_draws": len(finite),
    }


def independence(rows, folds, *, thresholds=(.375, .5, .625, .75), draws=8000,
                 seed=815, endpoint_tolerance=.5, relative_tolerance=.1, model=None):
    """Compare observed length exceedance with conditional independent endpoints.

    Each input record needs well, seed, layer, reference_md_length,
    upper_error and lower_error. Errors are signed prediction minus reference,
    in metres. Supply the same common double-hit records to each model call.
    The caller establishes reconstruction and cross-model common support.

    The lower-error donor distribution is recomputed in every bootstrap draw.
    A recipient whose donor pool is empty is omitted from both rates in that
    draw. All copies of the same physical well are excluded as donors. The
    optional relative tolerance is a fraction of the reference MD length.
    """
    records = _records(rows)
    ids, weights = _weights(folds, draws, seed)
    limits = np.asarray(tuple(thresholds), dtype=float)
    if limits.ndim != 1 or not len(limits) or not np.isfinite(limits).all() or (limits < 0).any():
        raise ValueError("Thresholds must be finite, nonnegative metre values.")
    if not math.isfinite(endpoint_tolerance) or endpoint_tolerance <= 0:
        raise ValueError("Endpoint tolerance must be positive and finite.")
    if relative_tolerance is not None and (not math.isfinite(relative_tolerance) or relative_tolerance <= 0):
        raise ValueError("Relative tolerance must be positive and finite, or None.")
    try:
        well_index = np.array([ids[row["well"]] for row in records], dtype=int)
        upper = np.array([row["upper_error"] for row in records], dtype=float)
        lower = np.array([row["lower_error"] for row in records], dtype=float)
        length = np.array([row["reference_md_length"] for row in records], dtype=float)
        strata_keys = [(row["layer"], row["seed"], folds[row["well"]]) for row in records]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid record or well absent from folds.") from error
    if (not np.isfinite(upper).all() or not np.isfinite(lower).all()
            or not np.isfinite(length).all() or (length <= 0).any()
            or (np.abs(upper) > endpoint_tolerance).any()
            or (np.abs(lower) > endpoint_tolerance).any()):
        raise ValueError("Records must have finite positive lengths and two endpoint hits.")
    for row in records:
        if "fold" in row and row["fold"] != folds[row["well"]]:
            raise ValueError("Record fold disagrees with the original well fold.")
    groups = {key: index for index, key in enumerate(dict.fromkeys(strata_keys))}
    strata = np.array([groups[key] for key in strata_keys], dtype=int)
    if len(set(zip(well_index, strata))) != len(records):
        raise ValueError("A well may contribute only one interval per layer-seed-fold stratum.")
    grid, grid_index = np.unique(lower, return_inverse=True)
    donors = np.zeros((len(ids), len(groups), len(grid)))
    np.add.at(donors, (well_index, strata, grid_index), 1)
    difference = np.abs(upper[:, None] - grid)
    hypothetical = difference[:, :, None] > limits
    actual = np.abs(lower - upper)[:, None] > limits
    threshold_names = [{"kind": "absolute", "tolerance_m": float(value)} for value in limits]
    if relative_tolerance is not None:
        hypothetical = np.concatenate(
            [hypothetical, (difference > relative_tolerance * length[:, None])[:, :, None]], axis=2
        )
        actual = np.column_stack([actual, np.abs(lower - upper) > relative_tolerance * length])
        threshold_names.append({"kind": "relative", "fraction": float(relative_tolerance)})
    observed = np.full((len(weights), actual.shape[1]), np.nan)
    expected = np.full_like(observed, np.nan)
    omitted = np.full(len(weights), np.nan)
    eligible_count = np.zeros(len(weights))
    flat_donors = donors.reshape(len(ids), -1)
    for start in range(0, len(weights), 64):
        stop = min(start + 64, len(weights))
        batch = weights[start:stop]
        recipient = batch[:, well_index]
        histogram = (batch @ flat_donors).reshape(len(batch), len(groups), -1)[:, strata]
        histogram -= recipient[:, :, None] * donors[well_index, strata]
        donor_count = histogram.sum(axis=2)
        eligible = recipient * (donor_count > 0)
        count = eligible.sum(axis=1)
        eligible_count[start:stop] = count
        total = recipient.sum(axis=1)
        omitted[start:stop] = np.divide(
            total - count, total, out=np.full_like(total, np.nan), where=total > 0
        )
        numerator_observed = eligible @ actual
        scaled = eligible / np.maximum(donor_count, 1)
        numerator_expected = np.einsum("btd,tdq,bt->bq", histogram, hypothetical, scaled)
        observed[start:stop] = np.divide(
            numerator_observed, count[:, None], out=np.full_like(numerator_observed, np.nan),
            where=count[:, None] > 0
        )
        expected[start:stop] = np.divide(
            numerator_expected, count[:, None], out=np.full_like(numerator_expected, np.nan),
            where=count[:, None] > 0
        )
    results = []
    for column, threshold in enumerate(threshold_names):
        results.append(dict(threshold, observed=_summary(observed[:, column]),
                            expected=_summary(expected[:, column]),
                            difference=_summary(observed[:, column] - expected[:, column])))
    return {
        "model": model,
        "input_records": len(records),
        "physical_wells": len(set(well_index)),
        "resampling_roster_wells": len(ids),
        "eligible_point_records": int(eligible_count[0]),
        "point_fraction_without_donor": float(omitted[0]),
        "max_bootstrap_fraction_without_donor": float(np.nanmax(omitted[1:])),
        "draws": draws,
        "seed": seed,
        "endpoint_tolerance_m": endpoint_tolerance,
        "thresholds": results,
    }


def dependence(rows, folds, *, draws=8000, seed=815):
    """Pool errors after centring each named horizon pair within every draw.

    Each record needs well, seed, upper_layer, lower_layer, upper_error and
    lower_error. Records are scored unique endpoint pairs in the same visible
    reference run. Construct identical support for all compared models before
    calling. The function returns diagnostics separately by horizon separation.
    """
    records = _records(rows)
    ids, weights = _weights(folds, draws, seed)
    by_lag = defaultdict(list)
    seen = set()
    for row in records:
        try:
            well = row["well"]
            upper_layer, lower_layer = row["upper_layer"], row["lower_layer"]
            a, b = float(row["upper_error"]), float(row["lower_error"])
            key = well, row["seed"], row.get("run"), upper_layer, lower_layer
            valid = (well in ids and isinstance(upper_layer, int) and isinstance(lower_layer, int)
                     and lower_layer > upper_layer and math.isfinite(a) and math.isfinite(b))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid signed-error pair record.") from error
        if not valid or key in seen:
            raise ValueError("Pair records must be finite, unique and ordered within known wells.")
        seen.add(key)
        by_lag[lower_layer - upper_layer].append((row, a, b))
    results = {}
    for lag, pairs in sorted(by_lag.items()):
        names = {(row["upper_layer"], row["lower_layer"]) for row, _, _ in pairs}
        group = {pair: index for index, pair in enumerate(sorted(names))}
        cells = np.zeros((len(ids), len(group), 6))
        for row, a, b in pairs:
            cells[ids[row["well"]], group[row["upper_layer"], row["lower_layer"]]] += [1,a,b,a*a,b*b,a*b]
        z = (weights @ cells.reshape(len(ids), -1)).reshape(len(weights), len(group), 6)
        count, sa, sb, aa, bb, ab = np.moveaxis(z, -1, 0)
        divisor = np.maximum(count, 1)
        va = np.maximum(0, (aa-sa*sa/divisor).sum(axis=1))
        vb = np.maximum(0, (bb-sb*sb/divisor).sum(axis=1))
        covariance = (ab-sa*sb/divisor).sum(axis=1)
        total = count.sum(axis=1)
        root = np.sqrt(va*vb)
        correlation = np.divide(covariance,root,out=np.full_like(root,np.nan),where=root>0)
        metrics = {"correlation": np.clip(correlation,-1,1)}
        for name, numerator in (("covariance",covariance),("upper_variance",va),
                                ("lower_variance",vb),("semivariance",(va+vb-2*covariance)/2)):
            metrics[name] = np.divide(numerator,total,out=np.full_like(total,np.nan),where=total>0)
        results[lag] = {
            "pairs": len(pairs), "physical_wells": len({row["well"] for row,_,_ in pairs}),
            "metrics": {name:_summary(values) for name,values in metrics.items()},
        }
    return {"draws":draws,"seed":seed,"by_horizon_separation":results}
