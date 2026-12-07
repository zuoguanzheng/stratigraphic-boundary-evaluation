"""Offline scoring of frozen proposals at the same well and boundary sites.

Each proposal moves one boundary while both neighbouring predictions remain
fixed. Inputs are prepared proposals. Reference depths enter only the scoring
functions. All distances and interval lengths use measured depth in metres.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import ndtr


SITE_COLUMNS = (
    "site_id", "well", "seed", "fold", "horizon", "original_md", "reference_md",
    "upper_predicted_md", "lower_predicted_md", "upper_reference_md", "lower_reference_md",
)
METRICS = ("delta_position_m", "delta_length_m", "new_error_m", "new_adjacent_length_error_m", "net_hit")
STRATEGIES = ("selective_research", "anchor_mean", "anchor_dtw")


def propose_at_site(site_id, origin, anchors, candidate_md, donor_projections):
    """Choose each strategy's landing using only frozen, prediction-side inputs.

    Donor projections are (relative-position MD, DTW MD) pairs from the same
    eligible donors. The caller supplies pre-screened, signed native moves.
    The order of the supplied candidates is the last tie breaker.
    """
    top, base = anchors
    moves = np.asarray(candidate_md, dtype=float)
    donors = np.asarray(donor_projections, dtype=float)
    if (not np.isfinite([top, origin, base]).all() or not top < origin < base
            or moves.ndim != 1 or not np.isfinite(moves).all()
            or len(set(moves)) != len(moves)
            or np.any((moves <= top) | (moves >= base) | (moves == origin))):
        raise ValueError("Supply unique nonzero native moves enclosed by the two predicted anchors.")
    if moves.size == 0 or donors.size == 0:
        reason = "no_native_candidate" if moves.size == 0 else "no_common_donor_projection"
        return [dict(site_id=site_id, strategy=s, candidate_md=None, available=False,
                     unavailable_reason=reason) for s in STRATEGIES]
    if donors.ndim != 2 or donors.shape[1] != 2 or not np.isfinite(donors).all():
        raise ValueError("Donor projections must be finite (relative-position, DTW) pairs.")
    same, dtw = donors.T
    mean = np.array([same.mean()])

    def opening_score(projected, depth):
        signed = np.sign(depth-origin)*(projected-origin)
        return round(1e6 * float(np.mean(ndtr((1.5-signed)/.5) - ndtr((.5-signed)/.5))))

    def landing_score(projected, depth):
        return float(np.mean(ndtr((depth+.5-projected)/.5) - ndtr((depth-.5-projected)/.5)
                             - ndtr((origin+.5-projected)/.5) + ndtr((origin-.5-projected)/.5)))

    result = []
    for strategy, (opening, landing) in zip(STRATEGIES, ((same, mean), (mean, mean), (dtw, dtw)), strict=True):
        scores = [(-opening_score(opening, d), -landing_score(landing, d), abs(d-origin), d, i)
                  for i, d in enumerate(moves)]
        primary, secondary, _, depth, _ = min(scores)
        result.append(dict(site_id=site_id, strategy=strategy, candidate_md=float(depth), available=True,
                           unavailable_reason="", opening_score=-primary, landing_score=-secondary))
    return result


def _required(frame, columns, name):
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"{name} lacks columns {sorted(missing)}")


def score_proposals(sites, proposals, tolerance_m=.5, strategies=None):
    """Return every site and strategy, keeping unavailable proposals explicit.

    ``sites`` has one row per site and the columns in ``SITE_COLUMNS``.
    ``proposals`` contains site_id, strategy, candidate_md and optionally
    available and unavailable_reason. Missing proposals are retained as
    unavailable. Supplied candidates must fall strictly between the unchanged
    neighbouring predictions. Hit tolerance includes its endpoints.
    """
    sites, proposals = sites.copy(), proposals.copy()
    _required(sites, SITE_COLUMNS, "sites")
    _required(proposals, ("site_id", "strategy", "candidate_md"), "proposals")
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("tolerance_m must be positive and finite")
    if sites.empty or sites.site_id.isna().any() or sites.site_id.duplicated().any():
        raise ValueError("sites must have unique nonmissing IDs and contain at least one site")
    if sites[["well", "seed", "fold", "horizon"]].isna().any().any():
        raise ValueError("site identifiers and folds must be present")
    if sites.groupby("well").fold.nunique().gt(1).any():
        raise ValueError("each physical well must belong to exactly one original fold")
    depths = sites[[c for c in SITE_COLUMNS if c.endswith("_md")]].to_numpy(dtype=float)
    if not np.isfinite(depths).all():
        raise ValueError("site depths must be finite")
    predicted_order = sites.upper_predicted_md.lt(sites.original_md) & sites.original_md.lt(sites.lower_predicted_md)
    reference_order = sites.upper_reference_md.lt(sites.reference_md) & sites.reference_md.lt(sites.lower_reference_md)
    if not predicted_order.all() or not reference_order.all():
        raise ValueError("site boundaries must be strictly ordered")
    if proposals[["site_id", "strategy"]].isna().any().any() or proposals.duplicated(["site_id", "strategy"]).any():
        raise ValueError("proposals must have unique nonmissing site-strategy keys")
    if not set(proposals.site_id).issubset(set(sites.site_id)):
        raise ValueError("proposal refers to an unknown site")
    if "available" not in proposals:
        proposals["available"] = proposals.candidate_md.notna()
    if not proposals.available.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("available must contain explicit boolean values")
    if "unavailable_reason" not in proposals:
        proposals["unavailable_reason"] = ""
    proposals = proposals[["site_id", "strategy", "candidate_md", "available", "unavailable_reason"]]
    selected = list(strategies) if strategies is not None else list(pd.unique(proposals.strategy))
    if not selected or len(selected) != len(set(selected)) or not set(proposals.strategy).issubset(selected):
        raise ValueError("strategies must be unique and include every proposal strategy")
    keys = pd.MultiIndex.from_product([sites.site_id, selected], names=["site_id", "strategy"]).to_frame(index=False)
    table = keys.merge(proposals, on=["site_id", "strategy"], how="left", validate="one_to_one", indicator=True)
    table["unavailable_reason"] = table.unavailable_reason.astype("string")
    absent = table["_merge"].eq("left_only")
    table.loc[absent, "available"] = False
    table.loc[absent, "unavailable_reason"] = "proposal_not_supplied"
    table["available"] = table.available.astype(bool)
    table["unavailable_reason"] = table.unavailable_reason.fillna("")
    if (table.available.eq(False) & table.unavailable_reason.eq("")).any():
        raise ValueError("unavailable proposals require an explicit reason")
    table = table.drop(columns="_merge").merge(sites[list(SITE_COLUMNS)], on="site_id", validate="many_to_one")
    good = table.available
    candidate = table.loc[good, "candidate_md"].to_numpy(dtype=float)
    if not np.isfinite(candidate).all():
        raise ValueError("available candidate depths must be finite")
    if not (table.loc[good, "upper_predicted_md"].lt(candidate) & table.loc[good, "lower_predicted_md"].gt(candidate)).all():
        raise ValueError("available candidates must lie strictly within the predicted neighbours")
    table["original_error_m"] = abs(table.original_md - table.reference_md)
    table["new_error_m"] = np.nan
    table.loc[good, "new_error_m"] = abs(table.loc[good, "candidate_md"] - table.loc[good, "reference_md"])
    table["delta_position_m"] = table.original_error_m - table.new_error_m
    upper_reference_length = table.reference_md - table.upper_reference_md
    lower_reference_length = table.lower_reference_md - table.reference_md
    table["original_upper_length_error_m"] = abs(table.original_md - table.upper_predicted_md - upper_reference_length)
    table["original_lower_length_error_m"] = abs(table.lower_predicted_md - table.original_md - lower_reference_length)
    table["new_upper_length_error_m"] = np.nan
    table["new_lower_length_error_m"] = np.nan
    table.loc[good, "new_upper_length_error_m"] = abs(table.loc[good, "candidate_md"] - table.loc[good, "upper_predicted_md"] - upper_reference_length[good])
    table.loc[good, "new_lower_length_error_m"] = abs(table.loc[good, "lower_predicted_md"] - table.loc[good, "candidate_md"] - lower_reference_length[good])
    table["original_adjacent_length_error_m"] = table.original_upper_length_error_m + table.original_lower_length_error_m
    table["new_adjacent_length_error_m"] = table.new_upper_length_error_m + table.new_lower_length_error_m
    table["delta_length_m"] = table.original_adjacent_length_error_m - table.new_adjacent_length_error_m
    table["old_hit"] = table.original_error_m.le(tolerance_m)
    table["new_hit"] = pd.Series(pd.NA, index=table.index, dtype="boolean")
    table.loc[good, "new_hit"] = table.loc[good, "new_error_m"].le(tolerance_m)
    table["outcome"] = "unavailable"
    table.loc[good, "outcome"] = np.select(
        [~table.loc[good, "old_hit"] & table.loc[good, "new_hit"].astype(bool),
         table.loc[good, "old_hit"] & ~table.loc[good, "new_hit"].astype(bool),
         table.loc[good, "old_hit"] & table.loc[good, "new_hit"].astype(bool)],
        ["recovered", "lost", "continued_hit"], default="continued_miss")
    for outcome in ("recovered", "lost", "continued_hit", "continued_miss"):
        table[outcome] = table.outcome.eq(outcome)
    table["net_hit"] = np.nan
    table.loc[good, "net_hit"] = table.loc[good, "new_hit"].astype(int) - table.loc[good, "old_hit"].astype(int)
    table["tolerance_m"] = float(tolerance_m)
    return table


def random_direction_control(scored, directions=(-1, 1)):
    """Average allowed random directions at each observed displacement magnitude.

    Candidate depths must stay strictly within the fixed predicted neighbours.
    Directions are enumerated, so this expectation has no Monte Carlo noise.
    This is an offline scoring comparator using the same manual reference.
    """
    if not directions or any(direction not in (-1, 1) for direction in directions) or len(set(directions)) != len(directions):
        raise ValueError("directions must be a nonempty unique selection of -1 and 1")
    _required(scored, (*SITE_COLUMNS, "strategy", "available", "candidate_md", "tolerance_m"), "scored")
    rows = []
    for _, item in scored.iterrows():
        base = {column: item[column] for column in ("site_id", "well", "seed", "fold", "horizon", "strategy")}
        feasible = []
        if item.available:
            magnitude = abs(item.candidate_md - item.original_md)
            feasible = sorted({item.original_md + direction*magnitude for direction in directions
                               if item.upper_predicted_md < item.original_md + direction*magnitude < item.lower_predicted_md})
        base["allowed_direction_count"] = len(feasible)
        base["random_control_available"] = bool(feasible)
        if feasible:
            proposals = pd.DataFrame({"site_id": [item.site_id]*len(feasible), "strategy": [str(i) for i in range(len(feasible))], "candidate_md": feasible})
            result = score_proposals(pd.DataFrame([item[list(SITE_COLUMNS)].to_dict()]), proposals, item.tolerance_m)
            for field in ("delta_position_m", "delta_length_m", "new_error_m", "new_adjacent_length_error_m"):
                base[f"expected_{field}"] = float(result[field].mean())
            base["expected_length_worse"] = float(result.delta_length_m.lt(0).mean())
            base["expected_recovered"] = float(result.recovered.mean())
            base["expected_lost"] = float(result.lost.mean())
        rows.append(base)
    return pd.DataFrame(rows)


def _well_weights(wells, folds, replicates, seed):
    rng = np.random.default_rng(seed)
    weights = np.ones((replicates+1, len(wells)), dtype=int)
    fold_values = [folds[well] for well in wells]
    for fold in sorted(set(fold_values), key=str):
        ids = [i for i, value in enumerate(fold_values) if value == fold]
        weights[1:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), replicates)
    return weights


def _estimates(values, weights, statistic):
    total = weights.sum(axis=1)
    good = total > 0
    result = np.full(len(weights), np.nan)
    if statistic == "mean":
        result[good] = weights[good] @ values / total[good]
    else:
        order = np.argsort(values)
        x = values[order]
        cumulative = weights[good][:, order].cumsum(axis=1)
        lower = (cumulative <= (total[good, None]-1)//2).sum(axis=1)
        upper = (cumulative <= total[good, None]//2).sum(axis=1)
        result[good] = (x[lower]+x[upper])/2
    return result


def paired_summary(scored, replicates=8000, seed=815, *, roster_folds=None):
    """Return availability, per-strategy summaries and paired contrasts.

    Resampling uses the supplied original well roster, or represented wells,
    carries seed repeats and sites together. Per-strategy statistics use its
    available sites. Contrasts use the common available sites for each pair.
    The median contrast is the median of site differences. Holm adjustment is
    applied over all strategy pairs for each metric and statistic separately.
    Percentile confidence intervals are pointwise.
    """
    _required(scored, ("site_id", "well", "fold", "strategy", "available", *METRICS), "scored")
    if not isinstance(replicates, int) or isinstance(replicates, bool) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if scored.empty or scored.duplicated(["site_id", "strategy"]).any() or scored.groupby("well").fold.nunique().gt(1).any():
        raise ValueError("scored records must have unique site-strategy keys and consistent well folds")
    active_folds = scored.drop_duplicates("well").set_index("well").fold.to_dict()
    folds = active_folds if roster_folds is None else dict(roster_folds)
    if any(well not in folds or folds[well] != fold for well, fold in active_folds.items()):
        raise ValueError("Every scored well must be assigned its original fold in roster_folds.")
    wells = list(folds)
    ids = {well: i for i, well in enumerate(wells)}
    weights = _well_weights(wells, folds, replicates, seed)
    strategies = list(pd.unique(scored.strategy))
    availability, summaries, contrasts = [], [], []

    def estimate(frame, metric, statistic, values):
        samples = _estimates(np.asarray(values, dtype=float), weights[:, frame.well.map(ids).to_numpy()], statistic) if len(frame) else np.full(replicates+1, np.nan)
        draws = samples[1:][np.isfinite(samples[1:])]
        ci = np.quantile(draws, [.025, .975]) if len(draws) and frame.well.nunique() > 1 else [np.nan, np.nan]
        return dict(metric=metric, statistic=statistic, records=len(frame), physical_wells=frame.well.nunique(),
                    point=samples[0], ci_low=ci[0], ci_high=ci[1], finite_draws=len(draws)), draws

    for strategy in strategies:
        all_sites = scored.loc[scored.strategy.eq(strategy)]
        available = all_sites.loc[all_sites.available]
        availability.append(dict(strategy=strategy, sites=len(all_sites), available=len(available), unavailable=len(all_sites)-len(available), physical_wells=available.well.nunique()))
        for metric in METRICS:
            for statistic in ("mean", "median"):
                row, _ = estimate(available, metric, statistic, available[metric])
                summaries.append(dict(strategy=strategy, **row))
    for first, second in combinations(strategies, 2):
        a = scored.loc[scored.strategy.eq(first) & scored.available]
        b = scored.loc[scored.strategy.eq(second) & scored.available]
        paired = a.merge(b, on="site_id", suffixes=("_first", "_second"), validate="one_to_one")
        if len(paired) and not paired.well_first.equals(paired.well_second):
            raise ValueError("paired sites must belong to the same physical well")
        frame = paired.rename(columns={"well_first": "well"})
        for metric in METRICS:
            if metric not in ("delta_position_m", "delta_length_m", "net_hit"):
                continue
            difference = paired[f"{metric}_first"] - paired[f"{metric}_second"]
            for statistic in ("mean", "median"):
                row, draws = estimate(frame, metric, statistic, difference)
                p = ((1 + np.count_nonzero(abs(draws-row["point"]) >= abs(row["point"])-1e-12)) / (len(draws)+1)
                     if len(draws) and row["physical_wells"] > 1 else np.nan)
                contrasts.append(dict(first=first, second=second, **row, p_centered_bootstrap=p))
    comparison = pd.DataFrame(contrasts)
    if len(comparison):
        comparison["p_holm"] = np.nan
        for _, positions in comparison.groupby(["metric", "statistic"]).groups.items():
            group = comparison.loc[positions].dropna(subset=["p_centered_bootstrap"])
            ordered = group.sort_values("p_centered_bootstrap").index
            adjusted = np.maximum.accumulate([min(1., comparison.loc[i, "p_centered_bootstrap"]*(len(ordered)-j)) for j, i in enumerate(ordered)])
            comparison.loc[ordered, "p_holm"] = adjusted
    return pd.DataFrame(availability), pd.DataFrame(summaries), comparison
