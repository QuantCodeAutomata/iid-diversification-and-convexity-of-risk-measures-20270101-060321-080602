# Guide for coding agents and contributors

Numerical verification of Ren and Wang (2027), "IID diversification and convexity of risk
measures" (arXiv:2612.50212v1). See `README.md` for the list of experiments.

## Layout

- `src/config.py`: every experiment parameter
- `src/`: flat library modules (`majorization`, `laws`, `generators`, `risk`, `exact`,
  `properties`, `suite`, `search`, `reporting`)
- `data/generate_synthetic.py`: the only source of inputs
- `exp/exp1.py` to `exp/exp7.py`: experiment scripts
- `tests/`: all pytest files
- `results/`: summary tables, figures and `RESULTS.md`

## Commands

```
pip install -r requirements.txt
python -m pytest
python -m pytest -m "not market_data"
python -m exp.exp1          # likewise exp2 to exp7, each in its full configuration
bash reproduce.sh           # tests and all experiments
```

## Conventions

- Parameters live only in `src/config.py`, as module-level UPPER_CASE variables.
- Inputs come only from `data/`; experiments do not generate their own.
- Every inequality check goes through `src/properties.py`, with common random numbers on
  both sides and the tolerance rule set in `src/config.py`.
- Tests run on synthetic inputs, with reduced Monte Carlo sizes in the integration tests.
  No test uses market data, so the marker filter above selects the whole suite.
- No API keys are needed. A secret, if one is ever added, belongs in an uncommitted `.env`.
- A rerun overwrites the files in `results/`. Check the numbers and verdicts in
  `results/RESULTS.md` against the new files and update them by hand.
