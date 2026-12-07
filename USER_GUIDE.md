# User guide

## Score frozen outputs

The input is a UTF-8 CSV with one row per well, seed and measured-depth
sample. Each prediction column shares the reference sample depths.

| Column | Input |
| --- | --- |
| `well` | Stable physical well ID. Use the same ID across seeds. |
| `seed` | Frozen prediction replicate ID. |
| `md` | Finite measured depth in metres, distinct within each well and seed. |
| `reference` | Ordered integer layer label in `0 .. layer_count-1`. Use `-100` for an unavailable reference label. |
| Any named prediction column | Integer layer label in the same layer dictionary. |

Use consecutive integer labels to represent the named order. For example,
`0, 1, 2` encodes three successive stratigraphic units. Row order is restored
by increasing MD within each well and seed. Gaps larger than the specified
maximum and unavailable reference labels break visible runs. A transition
depth is the MD of the first sample after the label change.

The following command scores the demo CSV. Use the same command with an
authorized or independently generated CSV by changing the input, model
columns and layer count.

```sh
python demo.py
python evaluate.py demo_output/synthetic_samples.csv --models workflow_a workflow_b workflow_c --layer-count 5 --endpoint-tolerance 0.5 --length-threshold 0.5 --max-gap 0.5 --out scored
```

- `--endpoint-tolerance` defines a hit with an inclusive upper bound.
- `--length-threshold` defines an exceedance with a strict lower bound.
- `--max-gap` defines the maximum intersample spacing inside a visible run.
- `--layer-count` is the size of the full named stratigraphic dictionary.
- `--models` identifies each prediction column to compare.

The whole-well scorer pairs the same directed transition within the same
visible run. It first maximizes the one-to-one match count and then minimizes
total absolute MD error. Boundary precision, recall and F1 pool wells
within each seed before averaging the seed-level scores.

For the interval scorer, the two uniquely corresponding reference and
predicted endpoints must be consecutive in their run. An extra predicted
transition, missing endpoint or ambiguous identity can make a length
unavailable. The signed endpoint error is prediction minus reference.
Signed length error is lower minus upper endpoint error. Signed centre error
is their average. The paired IoU is overlap divided by union length.

| Output | Contents |
| --- | --- |
| `boundary_counts.csv` | Per-well, seed and workflow true/predicted counts, TP and coverage. |
| `intervals.csv` | Per-reference-interval, per-workflow endpoints, match statuses, geometry and common support flags. |
| `targets.csv` | Named reference targets, signed errors, adjacent reconstruction availability and side-specific hits and length errors. |
| `summary.json` | Seed-pooled boundary scores, interval denominators, length statistics by endpoint-hit count and coverage-aware target success. |
| `stratified_intervals.csv` | Named-layer and reference-length quartile summaries at 0.375, 0.5, 0.625 and 0.75 m. |

An interval belongs to common reconstruction support when every supplied
workflow reconstructs it. A common double hit also requires both endpoints
to hit for every workflow. An empty length field means unavailable. In
`summary.json`, a rate with a zero denominator is `null`. For
coverage-aware target success, all defined neighbouring reference intervals
must be present, the target must hit, and all corresponding predicted
lengths must be available and within tolerance.

## Benchmark length error and signed-error dependence

Pass a stable, originally ordered `{well: fold}` mapping. The benchmark fixes
upper error and reference length. Its eligible lower-error donors are other
physical wells on the same named layer, seed and original fold in the common
double-hit set. Observed and expected rates share the identical weighted
support in each draw. If all eligible donors drop out, the matching
recipient is omitted from both rates in that draw.

```python
from demo import MODELS, synthetic_samples
from diagnostics import dependence, independence
from evaluate import score_samples, signed_error_pairs

samples, folds = synthetic_samples()
intervals, targets, _ = score_samples(samples, MODELS, 5)
common = intervals[intervals.common_two_hits & intervals.model.eq(MODELS[0])]
result = independence(common, folds, draws=8000, seed=815)
pairs = signed_error_pairs(targets)
spatial = dependence(pairs[pairs.model.eq(MODELS[0])], folds, draws=8000, seed=815)
```

The Python functions return counts and pointwise 95% physical-well
bootstrap limits. All records from a selected well, including repeated
seeds, have the same draw multiplicity. The benchmark reports absolute
thresholds in metres and a relative threshold of 10% by default. Dependence
uses common uniquely matched endpoints within a visible run, including
pairs unavailable for continuous interval reconstruction. It centres errors
within named boundary pairs for each lag and draw before computing
correlation, covariance, endpoint variances and semivariance.

## Compare local proposals at fixed sites

`replay.propose_at_site` takes a site identifier, starting MD, two
**predicted** flanking anchors, a shared menu of nonzero candidate MDs and
one projected pair per eligible donor (same-layer relative-position MD,
then anchor DTW MD). Input candidates, donor qualification and projections
must be prepared without receiver scoring labels. The three proposals use
the same donor list. The selective re-search and mean arms share the
mean-based landing score. Empty menus or donor lists produce explicit
unavailable proposals.

`replay.score_proposals` takes two tables. The site table requires
`site_id, well, seed, fold, horizon, original_md, reference_md,
upper_predicted_md, lower_predicted_md, upper_reference_md, lower_reference_md`.
The proposal table requires `site_id, strategy, candidate_md`. Include
`available` and `unavailable_reason` when marking a proposal unavailable.
Use an explicit strategy list if a strategy is absent from the proposal
table. The manual reference depths enter at this scoring stage.

```python
import json
import pandas as pd
from replay import paired_summary, random_direction_control, score_proposals

sites = pd.read_csv("demo_output/replay_sites.csv")
proposals = pd.read_csv("demo_output/replay_proposals.csv")
with open("demo_output/synthetic_folds.json", encoding="utf-8") as source:
    folds = json.load(source)
scored = score_proposals(sites, proposals, tolerance_m=0.5)
availability, metrics, comparisons = paired_summary(scored, roster_folds=folds)
control = random_direction_control(scored)
```

The output retains all site–strategy pairs. Positive improvement is pre-edit
absolute error minus proposal absolute error. Adjacent length error is the
sum of two absolute interval-length errors with flanking boundaries fixed.
Paired contrasts are computed over jointly available sites for each pair.
The random control averages geometrically allowed directions at the same
displacement magnitude. Holm adjustment is by metric and statistic across
strategy pairs.
