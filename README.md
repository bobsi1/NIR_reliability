# Evaluating the robustness of causal effect estimation methods using synthetic and real-world data.

## Goal
This repository includes the code of experiments with synthetic and real-world data. 
The goal of this study is to
systematically evaluate the reliability and 
robustness of causal effect estimators (IPW and T-learner) under varying 
data-generation conditions and to investigate 
their applicability to real-world observational data. 

The experimental design involves a gradual transition 
from an idealized randomized controlled trial (RCT) 
setting to synthetic data with statistical characteristics 
resembling those of a real-world dataset.

## Data

The [Cattaneo2](https://www.stata-press.com/data/r17/te.html) dataset is used as a reference dataset. It is an [excerpt](https://www.stata.com/manuals17/te.pdf) from the original dataset
from a study by [Matias D. Cattaneo](https://mdcattaneo.github.io/papers/Cattaneo_2010_JoE.pdf). In this work, the data is used only for methodological
purposes. This analysis is not intended to draw any medical conclusions about the consequences of
maternal smoking.

The dataset contains 4,642 observations. 
Treatment is `mbsmoke` (binary maternal smoking) and outcome is
`bweight` (newborn's weight in grams).

## How to run

### Prerequisites

- Python
- Git (for Py-Tetrad installation)
- JDK 21 or higher (required for Py-Tetrad)
- A Jupyter-compatible environment

The experiments were conducted using Python 3.14.0
and OpenJDK 21 on Windows 11.

1. Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/bobsi1/NIR_reliability.git
cd NIR_reliability
```

2. Download `cattaneo2.dta` from the official
[Stata Press website](https://www.stata-press.com/data/r17/te.html)
and place it in `cattaneo/data/` (create folder if it doesn't exist).

3. Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Run [EDA_cattaneo](cattaneo/EDA_cattaneo.ipynb) 
and all experiments from 1 to 9 consequentially.

## Structure

### Increasing the data complexity
#### RCT scenario
- [experiments_01](cattaneo/experiments/experiments_01.ipynb)

Initializing data-generation model (RCT scenario with constant effect -1) and getting the first ATEs.  
- [experiments_02](cattaneo/experiments/experiments_02.ipynb)

Fixing the model from 1st experiment and evaluating Bias and RMSE for the first time.
#### Observational scenario
- [experiments_03](cattaneo/experiments/experiments_03.ipynb)

Switching to the observational scenario. All other settings stay the same.
#### Covariate composition
- [experiments_04](cattaneo/experiments/experiments_04.ipynb)

Aligning the number and composition of covariates with the reference dataset.
Getting 17 covariates, includes 8 binary, 2 categorical and 7 numerical. 
Setting 6 confounders and 6 outcome predictors (remaining 5 is noise).
#### Statistical calibration
- [experiments_05](cattaneo/experiments/experiments_05.ipynb)

Aligning part of statistical characteristics with the reference dataset.
Calibrating the binary rate, categorical features skewness, 
associations between features (using Wasserstein distance),
treatment share and outcome noise.

### Treatment Assignment Strength and Overlap
- [experiments_06](cattaneo/experiments/experiments_06.ipynb)

Varying confounding parameter, which is a coefficient of dependence treatment assignment and covariates.
Involves two parts - first with fixed baseline propensity, second with varying baseline propensity for keep the treated share and real mean propensity on the same level.

### Unobserved Confounding
- [experiments_07](cattaneo/experiments/experiments_07.ipynb)

Two parts: first - excluding one confounder at a time, second - excluding all possible subsets of six true confounders.
Confounders are still affecting treatment and outcome, but now is unknown for estimators.

### Causal Structure Discovery and Adjustment sets Selection
- [experiments_08](cattaneo/experiments/experiments_08.ipynb)

Recovering causal structure using two different approaches - constraint-based (PC and FCi) and score-based (FGES).
Getting adjustment sets from graphs in three configurations - No background knowledge, Minimal background knowledge and Extended background knowledge.

### Application to Observational Data
- [experiments_09](cattaneo/experiments/experiments_09.ipynb)

Applying FGES method to a real-world data. Getting adjustment sets using two different approaches - manual and automated (as in 8th experiment).
Getting two sets manually - Full (17 covariates) and Domain knowledge (13 covariates).
Automatic search also includes three levels of background knowledge.

### EDA
- [EDA_cattaneo](cattaneo/EDA_cattaneo.ipynb)

Small exploration of reference dataset. Obtaining reference values for approximating a synthetic dataset.

### Auxiliary functions
- [procesing_functions](cattaneo/experiments/procesing_functions.py)

The functions used in the notebooks have been exported to a file.

### Plots parameters
- [plots_parameters](cattaneo/experiments/plots_parameters.py)

A separate file containing chart settings that apply to the entire project.