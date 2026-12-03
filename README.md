<h1 align="center">flyvis-circuit-bench</h1>

<p align="center"><b>How much of what a neural circuit relies on can you read off its wiring diagram? A benchmark
of circuit-discovery methods against exact ablation ground truth in a connectome-constrained model of the fly
visual system.</b></p>

Ground truth is the change in the network response when each of the 604 cell-type-to-cell-type connection classes
is switched off, in 10 trained [flyvis](https://github.com/TuragaLab/flyvis) models (Lappalainen et al., Nature
2024). A method is a ranking of those classes that does not see the ablations.

<p align="center">
  <a href="../../actions/workflows/ci.yml"><img alt="CI: GitHub Actions" src="https://github.com/natiixnt/flyvis-circuit-bench/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="Code: MIT" src="https://img.shields.io/badge/code-MIT-blue"></a>
  <a href="LICENSE-data"><img alt="Data: CC BY 4.0" src="https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey"></a>
  <img alt="Python 3.11 to 3.13" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue">
  <a href="https://doi.org/10.5281/zenodo.24254600"><img alt="DOI 10.5281/zenodo.24254600" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24254600.svg"></a>
  <a href="https://colab.research.google.com/github/natiixnt/flyvis-circuit-bench/blob/main/notebooks/score_your_method.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

**Headline, trained networks, 10 models.** Synapse count recovers **53%** of the achievable signal (AUROC
0.763), the sum of |weights| **76%** (AUROC 0.878), one gradient **92%** (AUROC 0.961) and attribution patching
**97%** (AUROC 0.987). These are the means in `results/results.json`. Intervals and the other methods are in the
[leaderboard](#leaderboard).

**Reproduce** the published tables, no GPU ([uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/natiixnt/flyvis-circuit-bench && cd flyvis-circuit-bench && uv run fcb download && uv run fcb reproduce --data data/measurements-v1.1.1 --check
```

That command fetches measurement package 1.1.1, checks its sha256 sums, rebuilds `results/results.json` and
`docs/results.md`, and compares them byte for byte. Score a new ranking in the browser:
[Open in Colab](https://colab.research.google.com/github/natiixnt/flyvis-circuit-bench/blob/main/notebooks/score_your_method.ipynb).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hero-dark.svg">
    <img alt="Share of the achievable signal, trained networks, 10 models, coloured by what the method needs:
    connectome only (class size 20%, synapse count 53%), trained weights (sum of weights 76%), forward pass
    without learned weights (source activity only 43%, synapse count x source activity 67%), trained weights and
    forward pass (|weights| x source SAE code 75%, |weights| x source activity 87%, |weights| x neuron activity
    88%), backward pass (gradient 92%, patching 97%)"
    src="docs/figures/hero-light.svg" width="520">
  </picture>
</p>

## TL;DR

We switched off, one at a time, each of the 604 cell-type-to-cell-type connection classes in 10 trained models of
the fly visual system ([flyvis](https://github.com/TuragaLab/flyvis), Lappalainen et al., Nature 2024) and
measured how much the network response changes. That is the ground truth. Attribution patching, which estimates
the same effect from gradients, is the reference: it recovers **97%** of the achievable signal (AUROC 0.987).
The question is how much the anatomy gives on its own.

- **Anatomy alone recovers about half.** Ranking connections by synapse count recovers 53% of the achievable
  signal (AUROC 0.763); synapse counts put 17 of the 61 most important connections in their own top 61
  (precision@61, a metric added after the preregistration).
- **One learned scalar per connection class closes about half of the remaining gap.** In flyvis a weight is
  synapse count times one trained strength per class; ranking by the sum of |weights| recovers 76% (AUROC
  0.878), 49% of the gap that synapse count leaves.
- **One backward pass gets you most of the way.** A single gradient reaches 92% (AUROC 0.961), against 97% for
  patching with 32 backward passes.
- **Activity without learned weights adds little on its own.** The mean |activity| of the source cell type, with
  no weights, recovers 43% (AUROC 0.715), less than synapse count. Synapse count times that activity recovers 67%
  (AUROC 0.833), up from 53% but below the sum of |weights| (76%). This is the activity of the trained network
  on held-out stimuli, not a recording from a fly; both rows were added after the preregistration.
- **This SAE does not beat summing the weights.** Features of the one sparse autoencoder we fit reach AUROC
  0.873, the plain sum of |weights| 0.878.
- **Refuted: training narrows the gap between patching and anatomy, it does not widen it.** On Spearman inside
  the top 61, the only measure that does not saturate in untrained networks, the gap in trained minus the gap
  in untrained networks is -0.705.

All four decisions written down before the replication held on 5 models analysed only afterwards, and on a
second stimulus set. Have a method that ranks connections? [Score it](#add-your-method) in a few minutes,
without a GPU, for connectome and weight based methods; activation and gradient methods need flyvis and torch.

Between models the effect of one connection class varies: the median Spearman correlation of the effect between
two models is 0.33 (v1.1, [docs/v1.1/z3.md](docs/v1.1/z3.md)), so the conclusions are about the ensemble, not
about the per-class effect in a single model.

## Why it matters

- **Connectomes are here; which connections matter is still open.** Whole-brain wiring diagrams of the fly now
  exist. This benchmark measures how far anatomy alone gets you in predicting which connections a trained network
  relies on, against a ground truth that is computed exactly instead of guessed.
- **A testbed for interpretability methods with a known answer.** Patching, gradients, activity-based scores and
  this SAE are compared on the same footing as anatomy, with the ceiling of the truth measured, so every score
  can be read as a share of what is achievable.

## Leaderboard

Trained networks, 10 models. Discovery = models 000-004, analysed first; replication = models 005-009, analysed
after the rules were fixed. AUROC is the preregistered primary metric; share of signal, AUPRC and precision@61
were added after the preregistration and change no decision.

| method | needs | AUROC [95% CI] | share of signal | discovery | replication | AUPRC | precision@61 |
|---|---|---|---|---|---|---|---|
| attribution patching | 32 backward passes | 0.987 [0.985, 0.989] | 97% | 0.987 | 0.987 | 0.889 | 0.816 |
| gradient | 1 backward pass | 0.961 [0.955, 0.967] | 92% | 0.961 | 0.961 | 0.804 | 0.715 |
| \|weights\| x neuron activity, per edge | trained weights + forward pass | 0.939 [0.922, 0.955] | 88% | 0.932 | 0.945 | 0.667 | 0.608 |
| \|weights\| x source activity | trained weights + forward pass | 0.936 [0.918, 0.952] | 87% | 0.929 | 0.942 | 0.651 | 0.598 |
| sum of \|weights\| | trained weights | 0.878 [0.855, 0.900] | 76% | 0.879 | 0.878 | 0.414 | 0.428 |
| \|weights\| x source SAE code | trained weights + forward pass + SAE fit | 0.873 [0.831, 0.904] | 75% | 0.859 | 0.888 | 0.488 | 0.474 |
| synapse count x source activity † | connectome + forward pass, no learned weights | 0.833 [0.813, 0.854] | 67% | 0.827 | 0.839 | 0.314 | 0.316 |
| synapse count | connectome only | 0.763 [0.737, 0.787] | 53% | 0.762 | 0.764 | 0.248 | 0.284 |
| source activity only † | forward pass, no learned weights | 0.715 [0.687, 0.744] | 43% | 0.704 | 0.727 | 0.200 | 0.190 |
| class size | connectome only | 0.601 [0.572, 0.633] | 20% | 0.599 | 0.603 | 0.150 | 0.187 |
| truth ceiling | 604 ablations | 1.000 [0.999, 1.000] | 100% | 1.000 | 1.000 | 0.998 | 0.974 |

† added after the study, not in the preregistered analysis.

AUROC measures how well a method's ranking of the 604 classes separates the top 10% by ablation effect (61 classes).
Share of signal = (AUROC - 0.5) / (ceiling - 0.5) per model: 0% is chance, 100% is as good as the truth agrees
with itself across two halves of the stimuli. The gap between patching and synapse count is 0.224, 95% CI [0.201, 0.248]
(bootstrap) and [0.195, 0.253] (Student t), positive in 10 of 10 models; on the discovery models alone it was
0.225 [0.196, 0.256] and [0.175, 0.276]. Every interval, per-model value, the untrained networks and the
second stimulus set: [docs/results.md](docs/results.md).

**Submitting.** Open a pull request that adds your row (the output of `fcb score`) and a link to the code that
produces your scores file; the [pull request template](.github/pull_request_template.md) lists what we check.
Details in [CONTRIBUTING.md](CONTRIBUTING.md#add-a-method-to-the-leaderboard).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/per-model-dark.svg">
    <img alt="Synapse count vs attribution patching in each of the 10 models, trained and untrained: in trained
    networks patching is close to the top for every model while synapse count spreads far lower; in untrained
    networks synapse count is higher and patching sits at the ceiling" src="docs/figures/per-model-light.svg"
    width="440">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/replication-dark.svg">
    <img alt="The four preregistered replication decisions for all 10 models, the discovery models and the
    replication models: every interval excludes zero in the preregistered direction"
    src="docs/figures/replication-light.svg" width="440">
  </picture>
</p>

Anatomy predicts the untrained networks better than the trained ones (AUROC of synapse count 0.865 against
0.763) because flyvis initializes every class strength from the connectome (weight sum = 0.01 x number of edges),
so before training each weight is a fixed function of the anatomy; training moves the strengths away from it.

## v1.1: exploratory analyses †

Added after the study, defined in [docs/analysis-plan-v1.1.md](docs/analysis-plan-v1.1.md) before they were run,
marked †; none changes a preregistered decision. `fcb reproduce` recomputes them from package 1.1.1.

- **Threshold ([Z1](docs/v1.1/z1.md)).** Moving the cut from the top 31 to the top 121 classes reorders no pair of
  methods (0 swaps among 45 pairs); synapse count stays between AUROC 0.745 and 0.763, patching between 0.982 and
  0.994.
- **Stimulus families ([Z2](docs/v1.1/z2.md)).** The truth from the 24 moving edges and the truth from the 16 Sintel
  clips agree (Spearman 0.991); patching reaches AUROC 0.986 on the edges and 0.987 on the clips, synapse count 0.758
  and 0.761.
- **Agreement between models ([Z3](docs/v1.1/z3.md)).** The effect of a class differs between models: median
  Spearman 0.33 between two models (1.00 between halves of the stimuli inside one model) and only 3 classes are in
  the top 61 of at least 9 of the 10 models. The effect measured in another model predicts the top 61 of a model with
  AUROC 0.727, below synapse count (0.763), and better than it in 32 of 90 model pairs.
- **Task truth ([Z4](docs/v1.1/z4.md)).** The ablation effect and the change of the optic-flow loss on the 16 Sintel
  clips agree at Spearman 0.667; of the 61 most important classes by ablation effect, 27 are also in the top 61 by
  task effect and 34 are not.
- **Silencing a whole type ([Z6](docs/v1.1/z6.md)).** Silencing all classes that leave one of the 63 source types at
  once has an effect with Spearman 0.976 to the sum of the effects of its classes; 12 types are masking and 7 are
  reverse. In 12 of 630 type x model pairs silencing breaks the dynamics of the network, so these conclusions rest on
  ranks.
- **Second-order correction ([Z7](docs/v1.1/z7.md)).** Patching with a Hessian-vector product correction reaches
  0.971 of the achievable signal against 0.969 for patching on the same 8 stimuli; the AUROC changes by +0.0007
  [-0.0009, +0.0021], so the interval includes zero.
- **Mean ablation ([result of the research repository](docs/v1.1/mean-ablation.md)).** Replacing the current of a
  class by its mean instead of zero keeps the order of the methods: patching 0.974 (0.987 for zeroing), synapse
  count 0.777 (0.763). This one is not recomputed by `fcb reproduce`, the measurements are not in the package.

## Quickstart

The command under the title is the whole check (about a minute on a laptop). It downloads measurement package
1.1.1, sha256-verified, into `data/measurements-v1.1.1`. `fcb reproduce --check` recomputes every table in
[docs/results.md](docs/results.md) and [results/results.json](results/results.json) and compares them byte for
byte. In a clone that does not have the package yet, `make quickstart` runs the same download and check.
`uv run fcb figures` redraws the figures. Re-running the measurements themselves (`fcb measure`: the truth and
every method of the leaderboard) needs flyvis and torch (`uv sync --extra measure`), see
[docs/methodology.md](docs/methodology.md#re-measuring).

## Add your method

A method is anything that gives each of the 604 connection classes a score (larger = more important) without
looking at the ablations. After the Quickstart:

```python
import numpy as np
from flyvis_circuit_bench import score

DATA = "data/measurements-v1.1.1"
inputs = score.method_inputs(DATA)  # per model: cell types, synapse counts, weights, edges; no truth

def my_method(x):  # one score per connection class
    return x["sum_abs_weight"] / x["n_edges"]  # mean |weight| per edge

np.savez("my_method.npz", **{model: my_method(x) for model, x in inputs.items()})
```

```bash
uv run fcb score --data data/measurements-v1.1.1 --scores my_method.npz --name "mean |weight| per edge"
# scores 0.827 AUROC
```

`fcb score` prints your row in the format of the [leaderboard](#leaderboard): AUROC with its 95% CI over the 10
models, share of signal, AUROC on the discovery and the replication models, AUPRC and precision@61 (how many of
the 61 most important connections are in your top 61). The fields `method_inputs` gives you are listed in
[docs/methodology.md](docs/methodology.md#method-inputs). Connectome and weight based methods run in a few
minutes without a GPU; methods that need activations or gradients load the flyvis models with
`uv sync --extra measure` (flyvis and torch). The same in a notebook:
[notebooks/score_your_method.ipynb](notebooks/score_your_method.ipynb)
([open in Colab](https://colab.research.google.com/github/natiixnt/flyvis-circuit-bench/blob/main/notebooks/score_your_method.ipynb)).

## How it works

1. **Ground truth by ablation.** For each of the 604 connection classes (all synapses from one cell type to
   another) we set its synaptic scale to 0 and record the response r of the central column of every cell type
   to 40 stimuli (24 moving edges, 16 Sintel movie clips). The effect is
   E(e) = mean over stimuli of ||r_e - r||² / ||r||². The binary truth is the top 10% of classes (61).
2. **Methods rank the classes without seeing E.** Synapse count, sum of |weights| and class size use only the
   connectome and parameters. Attribution patching is a first-order estimate of the same effect from 32 random
   output directions (32 backward passes instead of 604 ablations); the gradient uses one direction.
   |weights| x neuron activity (each edge's |weight| times the mean activity of its own source neuron),
   |weights| x source activity (the class's sum of |weights| times the mean |activity| of the source cell type)
   and |weights| x source SAE code are computed from the trained network's activity on held-out stimuli, with
   the learned weights. Source activity only and synapse count x source activity use the same activity and no
   learned weights; they were added after the preregistration.
3. **Networks.** 10 trained models of the released flyvis ensemble, and the same networks at flyvis
   initialization (untrained). Metrics: AUROC (primary), AUPRC, Spearman, and Spearman inside the top 61, which
   does not saturate when AUROC is 1.
4. **Statistics.** Mean over models with two 95% intervals (bootstrap over models and Student t); a result
   counts only when both agree. Details in [docs/methodology.md](docs/methodology.md).

## Related work

[FlyHack](https://arxiv.org/abs/2610.13018) (Dhawan, 2026) ablates the same 604 connection classes in the same
flyvis models 000-009 and scores integrated gradients and edge attribution patching against that truth;
exhaustive ablation as ground truth is not new here. What this benchmark adds: how much anatomy alone recovers on
one share-of-signal scale, a ladder of cheap proxies (weights, activity with and without weights, this SAE, a gradient), trained against
untrained networks with a refuted hypothesis, and a leaderboard. The readouts and truths differ (FlyHack: one
decoded optical-flow number per behaviour, truth = top 20, averaged over 20 model x behaviour pairs; here: central
column of every cell type, truth = top 61), so patching with zero ablation scores AUROC 0.927 there and 0.987 here; the results are complementary, not contradictory. Benchmarks with a known
answer in language models: [MIB](https://arxiv.org/abs/2504.13151) and
[InterpBench](https://arxiv.org/abs/2407.14494). More, with Beiran and Litwin-Kumar on why a connectome does not
pin down the dynamics: [docs/related_work.md](docs/related_work.md).

## Reproducibility

- **Rules before data.** Every decision rule was written down before the data it governs, and every later change
  is listed with its date and reason. The dated history is in a private repository. We publish sha256 sums of
  the original documents: the sums let anyone verify the documents once the dated history is released; an
  external time stamp (OSF) is planned. See [docs/preregistration.md](docs/preregistration.md).
- **Byte-identical reproduction.** `fcb reproduce --check` recomputes `results/results.json` and
  `docs/results.md` and compares them byte for byte; CI checks the code path on synthetic data on every push.
- **Checksums.** The release asset ships with `SHA256SUMS`; `fcb download` verifies the archive and every file
  inside it (sha256 of the archive 1.1.1 `sha256:ffcac2796b6748dd451bacc9b46515dd1c1b9755428cbf9bec12e6f79b7eb33d`; of the archive 1.1.0 `sha256:f21ee4573834dbfad4517da00da200c590df9f544a0d26df8d26b24f48db2bb3`; of the archive 1.0.0 `sha256:61d15c127b488eb96d0352d60e09f9f55349c91a2dac61dd90cfa236e53c1341`). The
  measurement files are byte-identical to the ones the study tables were computed from.
- **Determinism.** Fixed seeds (bootstrap 20261101, random directions per stimulus), sorted model order,
  figures without timestamps. Two devices were used (Apple silicon for models 000-004, CUDA for 005-009 and the
  second stimulus set); cross-device agreement was tested before use (see
  [docs/preregistration.md](docs/preregistration.md#deviations)).

## Negative results and limitations

- **Refuted: training narrows the gap between patching and anatomy, it does not widen it.** The measure is
  Spearman inside the top 61, the only one that does not saturate in untrained networks: the gap in trained
  minus the gap in untrained networks is **-0.705** [-0.752, -0.660 | t -0.779, -0.630]. On AUROC the gap looks
  0.091 larger after training only because patching hits the ceiling in untrained networks.
- **Zero ablation is the only truth.** Patching is a linearization of zeroing a class, so part of its 0.987 may
  come from matching the intervention rather than from finding what matters; it is a benchmark of methods
  against ablation, not evidence of "function beyond the wiring diagram". With mean ablation instead of zeroing the
  order of the methods holds ([v1.1](docs/v1.1/mean-ablation.md)); other interventions are untested.
- **The effect varies between models.** The median Spearman of the effect between two models is 0.33, and only 3
  classes are in the top 61 of at least 9 models. Rankings of methods hold on the ensemble average; the effect of a
  single class in a single model is not a stable quantity ([Z3](docs/v1.1/z3.md)).
- **Silencing a whole type can break the dynamics.** In 12 of 630 type x model pairs the effect is more than 1000
  times the median ([Z6](docs/v1.1/z6.md)); conclusions rest on ranks.
- **The task truth is small.** 16 Sintel clips, one decoder per model ([Z4](docs/v1.1/z4.md)).
- **No free lunch from cheap proxies.** The gradient (one backward pass) loses 0.026 AUROC to patching
  [-0.033, -0.019], 10 models. This SAE (0.873) does not beat the plain sum of |weights| (0.878); it is one
  configuration, not sparse autoencoders in general.
- **"Untrained" is not "random".** flyvis initialization sets each class's weight sum to 0.01 x its number of
  edges, so untrained networks already carry synapse-count structure (Spearman with synapse count 0.662).
- **A shuffled-weights network is undetermined.** Every preregistered way of permuting trained weights made the
  dynamics diverge in 4 or 5 of 5 models, so no ablation truth exists for it.
- **One model family.** One ensemble, 10 models, one readout (central columns), 40 + 24 stimuli; the second
  stimulus set has no natural movies. The conclusions are about this model, not about the fly. Full list:
  [docs/limitations.md](docs/limitations.md).

## Roadmap

- **A second model family.** One trained ensemble is the weakest point of v1.0.0. Next: a whole-brain leaky
  integrate-and-fire model of the fly built from the FlyWire connectome (Shiu et al.,
  [Nature 2024](https://doi.org/10.1038/s41586-024-07763-9)), with the same ablation truth and the same leaderboard.
- **Mean ablation in the package:** the mean-ablation measurements and their `fcb measure` step (today the result
  of v1.1 comes from the research repository and is not recomputed here).
- **External time stamp** for the rules of the next study (OSF) before its data exist. Release v1.1.2 is archived
  at [10.5281/zenodo.24254600](https://doi.org/10.5281/zenodo.24254600).
- **Measurement code for the second stimulus set** (moving bars). v1.0.0 ships measurement code for the truth and
  for every method in the leaderboard (`fcb measure --what all`); the second stimulus set is only in the package.
- **Your method.** Pull requests with new rows are welcome, see [Add your method](#add-your-method).

## Repository layout

```
src/flyvis_circuit_bench/   metrics, statistics, analysis, scoring, report, figures, CLI, download
src/.../measure/            optional measurement path (flyvis + torch)
results/results.json        all numbers, machine readable
notebooks/                  score your own method (runs in Colab)
docs/                       methodology, preregistration, results, limitations, related work, data, figures
tests/                      unit tests, synthetic end-to-end tests, byte-identical check on real data
```

## Citation

If you use the benchmark, the measurements or the code, please cite release v1.1.2, the version archived on
Zenodo (see also [CITATION.cff](CITATION.cff)). The version DOI is
[10.5281/zenodo.24254600](https://doi.org/10.5281/zenodo.24254600). The concept DOI
[10.5281/zenodo.24254599](https://doi.org/10.5281/zenodo.24254599) resolves to the latest archived version.
The BibTeX below is the Zenodo export for the version record.

```bibtex
@software{szczepanik_2026_24254600,
  author    = {Szczepanik, Natalia},
  title     = {flyvis-circuit-bench: a benchmark of circuit-discovery methods
               against ablation ground truth in the flyvis connectome model},
  month     = nov,
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.1.2},
  doi       = {10.5281/zenodo.24254600},
  url       = {https://doi.org/10.5281/zenodo.24254600}
}
```

Please also cite flyvis: Lappalainen, J. K. et al.
Connectome-constrained networks predict neural activity across the fly visual system. *Nature* 634, 1132-1140
(2024). https://doi.org/10.1038/s41586-024-07939-3

## License

Code: [MIT](LICENSE). Measurements, result tables, figures and documentation: [CC BY 4.0](LICENSE-data).
Contributions are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

Polski: [README.pl.md](README.pl.md).
