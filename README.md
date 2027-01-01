# IID diversification and convexity of risk measures

Numerical verification of Qinghua Ren and Ruodu Wang (2027), "IID diversification and
convexity of risk measures", [arXiv:2612.50212v1](https://arxiv.org/abs/2612.50212).

The paper asks when a preference for diversification across iid losses (IDM, IDC, IPM,
IPC) is equivalent to convexity of a law-invariant risk functional. This repository tests
its statements and examples on synthetic losses. Findings, deviations and items not
reproduced are in [`results/RESULTS.md`](results/RESULTS.md).

## Experiments

| Command | Content |
|---|---|
| `python -m exp.exp1` | Implication hierarchy (Proposition 2.2) |
| `python -m exp.exp2` | Expected-loss functionals (Proposition 3.1) |
| `python -m exp.exp3` | Shortfall risk measures (Theorem 3.2, Proposition 3.3, Example 3.4) |
| `python -m exp.exp4` | Optimized certainty equivalents (Theorem 3.5, Examples 3.6, 3.7) |
| `python -m exp.exp5` | Distortion risk measures (Theorem 4.2, Lemma 4.1, Example 4.3) |
| `python -m exp.exp6` | IDC without IPM (Example 5.1) |
| `python -m exp.exp7` | IPM without IDC (Example 5.2) |

## Usage

Run from the repository root.

```
pip install -r requirements.txt
python -m pytest
python -m exp.exp1
```

`bash reproduce.sh` installs the dependencies, runs the tests and runs all seven
experiments. It took about 13 minutes on 4 CPUs, with about 1.2 GiB of memory in use. No
market data or API keys are needed.

Each experiment overwrites its tables (`results/expN_*.csv`) and figure
(`results/expN_*.png`).

## Layout

- `src/`: parameters (`config.py`), majorization, laws of weighted sums, risk
  functionals, property checks and searches
- `exp/`: one script per experiment
- `data/`: synthetic losses, weights and random laws
- `tests/`: unit and integration tests
- `results/`: summary tables, figures and `RESULTS.md`
