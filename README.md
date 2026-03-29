# Reliability-aware LLM Reasoning for Uncertainty in Robot Perception

This repository contains code and analysis for experiments on reliability-aware language-model reasoning under uncertainty in robot perception. The project compares a baseline LLM approach with an uncertainty-aware agent and includes data, scripts, and analysis notebooks.

## Contents
- `baseline1_llm.py` - baseline LLM experiment script
- `my_uncertainty_agent.py` - uncertainty-aware agent implementation
- `data/` - dataset folders (ped_001, ped_004, ped_005, ped_006) with JSON and query CSVs
- `results/` - experiment outputs for each pedestrian dataset
- `analysis_results_*.ipynb` - Jupyter notebooks with analysis and plots

## Requirements
- Python 3.8+ recommended
- Install dependencies:

```
pip install -r requirements.txt
```

## Quick usage
- To run the baseline experiment (example):

```
python baseline1_llm.py
```

- To run the uncertainty-aware agent (example):

```
python my_uncertainty_agent.py
```

Note: Scripts may expect dataset paths or additional arguments depending on the experiment configuration. Check the top of each script for usage notes or adapt them to your needs.

## Data format
Each dataset folder in `data/` (e.g. `data/ped_001/`) contains:
- `ped_high.json`, `ped_medium.json`, `ped_low.json` — sensor/perception data variants
- `queries_high.csv`, `queries_medium.csv`, `queries_low.csv` — queries used for experiments

## Results
Outputs are saved under `results/<ped_id>/` and include CSV files such as `queries_high_baseline1_llm_results.csv` and `queries_high_uncertainty_agent3_results.csv` for comparison.

## Notebooks
Open the notebooks prefixed with `analysis_results_` to reproduce plots and analysis. They load results from the `results/` folder.

## Contact
If you have questions or want to reproduce the experiments, open an issue or contact the repository owner.
