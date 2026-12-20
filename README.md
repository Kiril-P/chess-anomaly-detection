# Unmasking the Board

**Which chess players deserve a closer look?** We compared seven anomaly detectors on a sample of 500,000 Lichess games. Of 17,909 player profiles, **312** met our rule for human review. A flag is a reason to inspect the games. It cannot establish whether someone cheated.

[Read the report](deliverables/report.pdf) · [View the slides](deliverables/final-presentation.pdf) · [See the poster](deliverables/poster.pdf) · [Explore the notebooks](notebooks/)

![First signal in each player explanation. Underdog win rate leads with 55, followed by comeback rate 38, rating volatility 36, best-move rate 35 and rating gain 33.](docs/images/review-signals.png)

Take those **55** profiles. Their most unusual signal was how often they beat opponents rated more than 100 points above them. A moderator could start by replaying those games. A fast-improving player might also win far more often than their rating suggests.

The [explanation file](results/player_explanations.csv) lists three signals per player. The chart counts the first one (`top_feature_1`) and shows the five most common. These explanations compare players with their rating peers after scoring. They don’t tell us which feature caused a model to vote.

## How 17,909 profiles became 312

We sampled the July 2016 Lichess export and focused on rapid and classical games. Players needed five games to enter the analysis and **15 to qualify for review**. That left 12,738 eligible players.

Three detectors vote on each profile. **Local Outlier Factor (LOF)** compares a player with their neighbours, an **autoencoder** tries to reconstruct the profile, and a **one-class SVM** checks whether it falls outside the region learned from training data.

| Votes among eligible players | Players | Decision |
| --- | ---: | --- |
| None | 11,435 | Leave out |
| One | 991 | Leave out |
| Two | 258 | Review |
| All three | 54 | Review first |

The 312 cases represent **2.45% of eligible players**. The [saved votes](results/all_player_results.csv) include everyone, so filter on `ensemble_flag` to reproduce the shortlist. Counting votes alone would include 536 players with too few games.

## Where the model struggled

We had no confirmed cheating labels. Instead, we added synthetic profiles to the held-out test set and asked how many ranked near the top. LOF scored highest on the first test.

| Synthetic test | Cases recovered by LOF | ROC-AUC | Average precision |
| --- | --- | ---: | ---: |
| Shift a subset of features in real profiles (`subtle`) | **31 of 50** in the top 50 | 0.971 | 0.720 |
| Improve accuracy and outcomes while keeping routine play patterns typical (`realistic_cheater`) | **1 of 100** in the top 100 | 0.740 | 0.065 |

The second test shows why a high ROC-AUC can still leave a moderator with a poor shortlist. Each test used a different number of synthetic cases and review slots. Neither measures the share of real cheaters caught.

[All seven detectors on the test set](results/holdout_evaluation.csv) · [How we generated the profiles](src/validation.py) · [Why only three models vote](decisions.md)

<details>
<summary>Training split, features and model comparison</summary>

We split players into 70% training, 15% validation and 15% test sets. We used training players to fit scaling and rating-band statistics. The [21 features](results/feature_importance.csv) include win rate relative to expectations, game length, opening depth, rating changes and centipawn loss.

Alongside the three voters, we evaluated a Z-score baseline, Isolation Forest, HDBSCAN and an autoencoder focused on move accuracy. On the subtle benchmark, LOF’s [five-fold training-set ROC-AUC](results/cv_summary.csv) was 0.959 ± 0.030 (mean ± standard deviation).

![Test ROC curves for five detectors on the subtle benchmark. LOF leads with an area under the curve of 0.971.](results/roc_curves_subtle.png)

</details>

## Reproduce the work

**For a quick walkthrough**, the repo includes 20,058 games in [games.csv](data/raw/games.csv). The notebooks use this smaller dataset, so their numbers differ from the full experiment. [Notebook 03](notebooks/03_modeling.ipynb) also reads the saved full-run results for comparison.

Use **Python 3.10+**; the project recommends 3.12. Install the listed dependencies in a virtual environment:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell. Alternatively, use `conda env create -f environment.yml` followed by `conda activate chess-anomaly`. A short checkout path can help avoid Windows/Jupyter path-length issues.

### Quick checks and notebook walkthrough

```sh
python -m pytest
python -c "from src.data_loader import load_raw; print(load_raw().shape)"
jupyter lab notebooks/01_eda.ipynb
```

The eight tests check feature aggregation and feature-matrix behavior. The small dataset should load with shape `(20058, 16)`.

### Full research pipeline

1. Download the [large chess dataset from Kaggle](https://www.kaggle.com/datasets/arevel/chess-games), using its website or an authenticated Kaggle CLI.
2. Extract the July 2016 CSV and place it at **`data/raw/lichess_jul2016.csv`**. This large file is not included in the repository.
3. From the repository root, run:

```sh
python -m src.pipeline
```

The module entry point selects the Lichess dataset and extended features. A full run can take hours and writes into `results/`; preserve the committed outputs before regenerating them. Saved results are already available for inspection without retraining. Dependency versions are lower-bounded rather than locked, so a fresh environment is not a promise of bit-for-bit reproduction.

Optional Stockfish analysis of the small dataset uses `STOCKFISH_PATH` or a `stockfish` executable on PATH. See [`src/config.py`](src/config.py) for dataset paths, sample size, eligibility thresholds, and model settings.

## Code map

| Path | Responsibility |
| --- | --- |
| [`src/lichess_loader.py`](src/lichess_loader.py), [`src/data_loader.py`](src/data_loader.py) | Data loading and player records |
| [`src/features.py`](src/features.py) | Aggregation and feature engineering |
| [`src/models.py`](src/models.py) | Anomaly detectors and ensemble |
| [`src/validation.py`](src/validation.py) | Synthetic injection and evaluation |
| [`src/interpretation.py`](src/interpretation.py) | Diagnostics and explanations |
| [`src/pipeline.py`](src/pipeline.py) | Experiment orchestration |

---

Machine Learning Foundations · IE University, 2026 · Christoph, Kiril, Ali and Georgy
