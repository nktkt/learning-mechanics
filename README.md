# Learning Mechanics

This repository implements a compact experimental toolkit inspired by
[arXiv:2604.21691v1](https://arxiv.org/html/2604.21691v1), "There Will Be a
Scientific Theory of Deep Learning".

The paper is a research-program paper rather than a single algorithm. This
implementation turns its most operational claims into measurable code:

- solvable and controlled toy learning systems;
- macroscopic training statistics;
- edge-of-stability sharpness measurements;
- lazy-to-rich learning diagnostics through parameter and NTK drift;
- first-layer neural feature ansatz alignment;
- deep-linear conservation-law drift;
- empirical power-law fitting and batch-size scaling recipes.

## Requirements

- Python 3.10+
- PyTorch
- NumPy
- Matplotlib

## Quick Start

Install the package in editable mode:

```bash
python3 -m pip install -e .
```

Run the demo experiment:

```bash
python3 -m learning_mechanics demo --steps 100 --out runs/demo
```

This writes:

- `runs/demo/config.json`
- `runs/demo/metrics.jsonl`
- `runs/demo/metrics.csv`
- `runs/demo/metrics.png`

Fit a scaling law:

```bash
python3 -m learning_mechanics fit-scaling --x 1000,3000,10000 --y 0.21,0.13,0.08
```

Transfer a learning rate across batch sizes:

```bash
python3 -m learning_mechanics batch-scale --optimizer sgd --lr 0.1 --batch-size 256 --new-batch-size 1024
```

Compare widths as a lazy/rich learning diagnostic:

```bash
python3 -m learning_mechanics width-sweep --widths 16,32,64 --steps 120 --out runs/width-sweep
```

Compare learning rates against edge-of-stability statistics:

```bash
python3 -m learning_mechanics lr-sweep --lrs 0.003,0.01,0.03,0.1 --steps 120 --out runs/lr-sweep
```

Run a deep-linear conservation-law experiment:

```bash
python3 -m learning_mechanics deep-linear --steps 200 --out runs/deep-linear
```

Compare analytic and PyTorch dynamics in aligned deep-linear singular modes:

```bash
python3 -m learning_mechanics linear-modes --steps 200 --out runs/linear-modes
```

Run the recommended paper-style suite:

```bash
python3 -m learning_mechanics suite --out runs/paper-suite
```

The suite runs the demo dynamics, width sweep, learning-rate sweep, deep-linear
conservation experiment, analytic linear-mode comparison, and a width
scaling-law fit. It writes a top-level `summary.json` and `report.md`, plus
per-experiment artifacts in subdirectories.

## CLI Commands

```bash
python3 -m learning_mechanics demo
python3 -m learning_mechanics width-sweep
python3 -m learning_mechanics lr-sweep
python3 -m learning_mechanics deep-linear
python3 -m learning_mechanics linear-modes
python3 -m learning_mechanics suite
python3 -m learning_mechanics fit-scaling --x 1000,3000,10000 --y 0.21,0.13,0.08
python3 -m learning_mechanics batch-scale --optimizer sgd --lr 0.1 --batch-size 256 --new-batch-size 1024
```

## API Example

```python
from learning_mechanics.experiments import ExperimentConfig, run_toy_mechanics_experiment

config = ExperimentConfig(steps=200, lr=0.03, width=64, depth=2)
result = run_toy_mechanics_experiment(config)

for row in result.metrics:
    print(row["step"], row["train_loss"], row["edge_of_stability"])
```

## What Is Implemented

The toolkit treats learning as a measurable dynamical system. During training it
records losses, gradient norm, top Hessian eigenvalue, the learning-rate-scaled
sharpness `eta * lambda_max`, parameter displacement from initialization, NTK
alignment to initialization, and input-gradient/first-layer Gram alignment.
The sweep commands summarize these quantities across widths and learning rates,
while `deep-linear` tracks how gradient descent preserves the layer-balancing
quantities that are exactly conserved under gradient flow.

These are not a complete theory of deep learning. They are executable probes for
the concrete quantities the paper emphasizes: training dynamics, hidden
representations, final weights, performance, hyperparameters, and empirical
regularities.
