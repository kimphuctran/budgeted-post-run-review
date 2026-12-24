# Budgeted post-run review for adaptive control-chart selection

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

**Kim Phuc Tran. Quality and Reliability Engineering International, accepted December 2026.**

Research code for adaptive monitoring with a finite review budget. The method
chooses among qualified control charts using a belief about the operating
regime. After a monitored run it can request an informative response, update
the belief and reserve remaining reviews for future decisions.

## Interactive replay dashboard

![Policy cost and review-budget dashboard from a completed synthetic replay](docs/images/replay-dashboard.png)

Open [the example HTML report](docs/replay-dashboard.html) locally in a browser
after cloning or downloading the repository. The data-schema selector updates
the policy comparison without requiring a server.

To regenerate the report from a fresh synthetic replay:

```bash
python quick_replay.py --campaigns 100 --output runs/interface-example
python report_dashboard.py runs/interface-example
```

The example shows 100 paired campaigns for each of five synthetic tasks
(500 paired campaigns, nine policies), with 24 runs per campaign and at most
four reviews. It is an illustrative quick replay, not the full paper experiment
or evidence of statistically significant superiority.

## Installation and quick execution

Python 3.12 is the reference environment. The following six packages are
sufficient for the core replay; the complete study uses additional dependencies
in `requirements_colab.txt`. A C++ compiler is needed for compiled-kernel studies.

```bash
python -m pip install -r requirements.txt
python code/rl.py
python code/generate_banks.py --self-test
python quick_replay.py --campaigns 20
```

Five independent synthetic monitoring banks, one per data schema, are included
with the recorded metadata and archive hashes:

- continuous univariate and multivariate;
- binomial and Poisson univariate;
- multinomial multivariate.

The quick replay freezes selection models before assessment data are read,
evaluates nine policies and writes a new directory under `runs/`. It is an
execution example, not the full paper experiment. Specify a new output directory
for subsequent runs. The latent-regime oracle is a simulation benchmark and
not a deployable policy.

## Full synthetic design

The source and frozen protocol files are retained from the final computational
package. Generate the remaining bank inputs using the original independent
calibration, certification, selection and assessment phases:

```bash
python code/generate_banks.py --workers 2 --resume
python code/run_study.py --prepare --self-test
python code/run_study.py --primary
python code/run_study.py --sensitivities
```

The primary design uses 40 tasks and 400 campaigns per task. The source also
includes the operational and supervised comparisons, matched ARL studies,
permanent-shift kernel, Phase I diagnostics, feedback adapter and explanation
studies. These extensions have separate inputs and may require the optional
packages and original data preparation. See the protocol files and
script-specific command line help.

| Component | Purpose |
| --- | --- |
| `code/charts.py`, `generate_banks.py` | Chart definitions and independent banks |
| `code/rl.py`, `run_study.py` | Belief-based planning and campaign replay |
| `code/decision_explanations.py`, `feedback_adapter.py` | Interpretable review decisions |
| `code/revision_*.py` | Operational, Phase I and supervised extensions |
| `r2/spc_metrics/` | Permanent-shift run-length assays |
| `r2/case_data/` | NASA milling application code |

## Data and scope

The real-data case studies require their respective original inputs; raw
MetroPT, piston-ring and NASA observations are not redistributed here.
See [DATA_ATTRIBUTION.txt](DATA_ATTRIBUTION.txt) for original sources, expected
transformations and attribution. No case-study model checkpoints, private
submission documents, manuscript, reviewer correspondence or historical
results are included. Some reporting scripts depend on results regenerated
by the corresponding full study.

The policy self-test, chart-bank self-test (five schemas) and a five-task,
12-campaign-per-task replay were run successfully on Python 3.12.16 with
NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and scikit-learn 1.8.0. The complete
large-sample experiment and all application extensions were not rerun in this
repository preparation.

## Citation

Tran, K. P. (in press). Budgeted post-run review for adaptive control-chart
selection. *Quality and Reliability Engineering International*.
