# Stratigraphic Boundary Evaluation

Python reference implementation of a paired-boundary protocol for evaluating
frozen predictions from automated well-log stratigraphic subdivision. It
scores named boundary picks, audits reconstruction of adjacent intervals and
measures along-well measured-depth (MD) length error conditional on boundary
hits. It also implements the donor-error benchmark and fixed-site replay
used to interpret the evaluation.

## Install and run

Use Python 3.10 or 3.11. The tested environment is Python 3.10.9 with the exact
direct dependencies in [requirements.txt](requirements.txt). Run these
commands from the repository root in a fresh Python virtual environment.

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -v
```

The demo generates eight synthetic wells and two predictions per workflow
and well, one per demonstration seed. It writes the input CSV, interval and
target ledgers, boundary counts, coverage and tolerance summaries, a
conditional donor-error benchmark, paired site proposals and replay
statistics to `demo_output/`. It runs on a CPU and takes a few seconds for
the example with 8,000 bootstrap draws. The expected interval denominator
flow is **46 reference → 44 commonly reconstructed → 42 common double hits**.

The example includes a missing-reference segment, an interval with an
intervening spurious transition, and an interval whose endpoints both hit
while its length exceeds the tolerance.

## Use and interpretation

- [User guide](USER_GUIDE.md) gives the input schema, worked examples, settings and output definitions.
- [Reproducibility scope](REPRODUCIBILITY.md) maps the implementation to the manuscript and explains field-data access.
- [MIT license](LICENSE) covers the public source and accompanying documentation.
- Run `python evaluate.py --help` for scoring existing prediction CSVs.

This repository uses metres of measured depth throughout. The field tables
require the authorized reference and prediction inputs. The synthetic
outputs demonstrate the computation and are separate from the reported
field estimates.
