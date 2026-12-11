# Conjunction Predictor

A Python tool that downloads public satellite and debris orbit data from CelesTrak, propagates every object forward in time with SGP4, and finds pairs that pass dangerously close to each other (conjunctions). It uses a KD-tree spatial index instead of brute force, with a sampling bound that guarantees no close approach is missed.

> Educational/portfolio project. Not for real collision-avoidance decisions.

## Getting started

Requires Python 3.10+ and git.

```bash
git clone https://github.com/krishnah15/Conjunction-Predictor.git
cd Conjunction-Predictor
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

Install and run the tests:

```bash
python -m pip install -U pip
pip install -e ".[dev,viz]"
pytest -q
```
