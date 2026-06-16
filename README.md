# ML Inference Comparison

Comparing classical and machine learning methods for statistical estimation on tabular data.

**Paper:** *Machine Learning for Estimation: Comparing Tree Ensembles and Deep Learning on Tabular Data* — submitted to *Computational Statistics & Data Analysis* (CSDA).

## Repository Structure

```
ML-Inference-Comparison/
├── paper/          # LaTeX source for the manuscript
│   ├── paper.tex
│   ├── refs.bib
│   ├── cas-sc.cls           # Elsevier CAS template (single column)
│   ├── cas-common.sty
│   └── cas-model2-names.bst
├── scripts/        # Experiment code
│   ├── simulate_with_tuned_dnn.py    # Main simulation (500 reps × 4 scenarios)
│   ├── conformal_prediction.py       # Conformal prediction coverage
│   ├── paired_ttest.py               # Paired t-tests + Cohen's d
│   ├── sample_size_sensitivity.py    # Sample size analysis (n=200,500,2000)
│   ├── run_real_data.py              # PIMA + Home Credit experiments
│   ├── run_superconductivity.py      # Superconductivity regression
│   ├── run_higgs.py                  # HIGGS classification (1M obs)
│   ├── coverage_analysis.py          # Bootstrap coverage (deprecated by CP)
│   ├── tree_tuning.py                # Grid search for tree models
│   └── run_all_experiments.sh        # Batch run script
├── results/        # Experiment outputs (JSON)
│   ├── simulation_results_tuned_dnn.json  # MSE results (500 reps)
│   ├── cp_coverage_results.json           # Conformal prediction coverage
│   ├── paired_ttest_results.json           # t-tests + Cohen's d
│   ├── sample_size_results.json           # Sample size sensitivity
│   ├── real_data_results.json             # Real data (PIMA, HC, SC, HIGGS)
│   ├── tree_tuning_results.json           # Tree model grid search
│   └── coverage_results.json              # Bootstrap coverage (deprecated)
└── figures/        # Figures (to be added)
```

## Methods Compared

1. **OLS** — Ordinary Least Squares
2. **Ridge Regression** — L2-regularized linear regression
3. **Lasso** — L1-regularized linear regression
4. **Random Forest** — 200 trees, max depth 10
5. **XGBoost** — Gradient boosting (level-wise)
6. **LightGBM** — Gradient boosting (leaf-wise)
7. **MLP** — Single hidden layer (50 units)
8. **DNN** — Three hidden layers (128-64-32)
9. **DNN (tuned)** — Wider architecture with batch norm & scheduling

## Simulation Scenarios

| Scenario | Description | p | Signal |
|----------|------------|---|---|
| Linear | $y = X\beta + \varepsilon$ | 10 | All non-zero |
| Semiparametric | $y = X\beta + 0.3\sin(X_1) + \varepsilon$ | 10 | Mild misspecification |
| Nonlinear | $y = \sin X_1 + \log(1+\vert X_2\vert) + X_3X_4 + \varepsilon$ | 10 | Strong smooth nonlinearity |
| High-dimensional sparse | $y = X\beta + \varepsilon$ | 100 | 5 non-zero |

## Real Datasets

| Dataset | n | p | Task |
|---------|---|----|------|
| PIMA Diabetes | 768 | 8 | Classification |
| Home Credit | 307,511 | 66 | Classification |
| Superconductivity | 21,263 | 81 | Regression |
| HIGGS | 1,000,000 | 28 | Classification |

## Requirements

- Python 3.12+
- scikit-learn ≥ 1.4
- XGBoost ≥ 2.0
- LightGBM ≥ 4.0
- PyTorch ≥ 2.0
- numpy, scipy

## Reproducing Experiments

```bash
# All experiments
bash scripts/run_all_experiments.sh

# Individual experiments
python3 scripts/simulate_with_tuned_dnn.py    # Main simulation
python3 scripts/conformal_prediction.py       # CP coverage
python3 scripts/paired_ttest.py              # t-tests
python3 scripts/sample_size_sensitivity.py   # Sample size
python3 scripts/run_real_data.py             # Real data
```

## Results Summary

- **Linear/near-linear**: OLS/Ridge/Lasso optimal
- **Smooth nonlinearity** (n ≥ 500): DNN achieves lowest MSE
- **Discrete/threshold nonlinearity**: Tree ensembles dominate
- **High-dimensional sparse**: Lasso preferred
- **Uncertainty quantification**: All methods maintain valid CP coverage (~90.5%)

**Repository:** https://github.com/wyp629929/ML-Inference-Comparison

## Citation

```bibtex
@article{wang2025machine,
  author = {Wang, Yaoping},
  title = {Machine Learning for Estimation: Comparing Tree Ensembles and Deep Learning on Tabular Data},
  journal = {Computational Statistics \& Data Analysis},
  year = {2025}
}
```

## License

MIT
