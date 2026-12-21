# Air Quality Intelligence Lab

### Estimating Carbon Monoxide Concentrations with Low-Cost Sensor Measurements

**Author:** Abdelrahman Mohamed Elsayed

![Air Quality Intelligence project poster](reports/figures/project_summary_poster.png)

I built this project to explore how machine learning can use low-cost gas-sensor readings to estimate carbon monoxide (CO) concentrations. I wanted to look beyond a single accuracy score, so I also examined how the models behave over time, how their errors are distributed, and what happens when sensor inputs become unavailable.

The main deliverable is an executed Jupyter Notebook with its saved outputs. I have also included a browser-based gallery of the interactive Plotly figures and the result tables recovered from that notebook.

> **Important scope note:** this is a same-timestamp regression task. The model estimates the reference CO value using sensor measurements recorded at the same time. It is not a future forecasting system, and the single-station dataset does not establish performance at other locations.

---

## Project snapshot

| Item | Details |
|---|---|
| Dataset | [UCI Air Quality Dataset](https://archive.ics.uci.edu/dataset/360/air+quality) |
| Target | `CO(GT)` |
| Raw observations | 9,471 rows |
| Cleaned observations | 9,357 rows |
| Labeled observations used for supervised learning | 7,674 |
| Predictors | 15 engineered and sensor-based features |
| Split | Chronological 80% train / 20% test |
| Training observations | 6,139 |
| Held-out test observations | 1,535 |
| Selected model | Extra Trees Regressor |
| Main tools | Python, NumPy, pandas, scikit-learn, Matplotlib, Plotly, ipywidgets |

## Main result

Extra Trees was selected using walk-forward cross-validation on the training period only. It was then fitted on the complete training period and evaluated once on the later chronological holdout.

| Model | Holdout RMSE (mg/m³) | Holdout MAE (mg/m³) | R² |
|---|---:|---:|---:|
| **Extra Trees** | **0.594** | **0.355** | **0.805** |
| Random Forest | 0.598 | 0.362 | 0.802 |
| Histogram Gradient Boosting | 0.598 | 0.376 | 0.802 |
| Ridge Regression | 0.617 | 0.369 | 0.789 |
| RBF SVR | 0.675 | 0.456 | 0.748 |
| Hourly mean baseline | 1.127 | — | — |

The hourly baseline is a simple reference that predicts from the training-set mean for the corresponding hour of day. It is included for context, not as a tuned competing model. The values above are rounded to three decimal places from the saved evaluation output.

## What I worked through

1. **Data loading and quality checks** — parsed the hourly records, handled the dataset's `-200` missing-value marker, checked timestamps and missingness, and retained observations with a reference CO measurement for supervised learning.
2. **Exploratory analysis** — examined temporal patterns and the availability of sensor signals.
3. **Feature engineering** — combined sensor measurements with cyclical hour and weekday features, weekend and rush-hour indicators, and a sensor ratio.
4. **Time-aware model selection** — compared Ridge Regression, Random Forest, Extra Trees, Histogram Gradient Boosting, and RBF SVR with `TimeSeriesSplit` on the training period.
5. **Holdout evaluation and diagnostics** — compared RMSE, MAE, and R², then inspected prediction residuals and error patterns.
6. **Model interpretation** — used permutation importance to examine which inputs the fitted model relies on.
7. **Prediction intervals** — estimated and calibrated an 80% nominal interval using a separate chronological calibration segment.
8. **Sensor failure experiments** — simulated unavailable sensor channels and measured the resulting change in test error.
9. **Drift monitoring and recalibration** — calculated Population Stability Index (PSI) values and compared a fixed model with an expanding-window refit experiment.
10. **Neural network from scratch** — implemented a multilayer perceptron in NumPy, including forward propagation, backpropagation, Adam optimization, numerical gradient checking, and early stopping.
11. **PCA and interactive reporting** — explored the sensor feature space and assembled interactive visual outputs.

## Reliability findings

- The saved notebook reports **87.5% empirical coverage** for the nominal 80% prediction interval on the held-out test period, with a mean interval width of **1.545 mg/m³**.
- In the saved sensor stress test, the worst tested scenario was **all gas sensors unavailable**, with RMSE **1.113 mg/m³**. The best tested outage scenario was **S3 unavailable**, with RMSE **0.588 mg/m³**. A result slightly better than the healthy-sensor case should be interpreted as a test-period observation, not evidence that removing a sensor improves the system in general.
- The NumPy neural network's maximum reported relative gradient-check error was **7.13 × 10⁻¹¹**. This supports the numerical consistency of the checked gradients; it does not, by itself, establish that the neural network is the best predictive model.

These results are specific to one chronological holdout from one monitoring station. Prediction-interval coverage is empirical, temporal observations are dependent, and simulated missing channels do not represent every possible hardware fault.

## Visual results

The saved notebook contains **19 Plotly visual outputs**, which are included as individual HTML pages in the gallery.

- [Open the interactive Plotly figure gallery](docs/index.html)
- [Open the full static notebook report](docs/notebook_report.html)
- [Open the executed notebook](notebooks/Air_Quality_Intelligence.ipynb)
- [View the saved project poster](reports/figures/project_summary_poster.png)
- [Download the model leaderboard](reports/model_leaderboard.csv)
- [Download the sensor failure results](reports/sensor_failure_results.csv)
- [Download the walk-forward CV results](reports/walk_forward_cv_results.csv)
- [Open the static HTML notebook report](reports/notebook_report.html)


The GitHub file preview does not execute notebook JavaScript or ipywidgets. For that reason, the Plotly charts are also provided as ordinary HTML pages. The `docs/` folder is ready for GitHub Pages, and the included Actions workflow deploys it after you push to `main` (once Pages is configured to use GitHub Actions). The saved Plotly pages load Plotly.js from its CDN, so viewers need an internet connection.

## Repository structure

```text
air-quality-intelligence/
├── README.md
├── requirements.txt
├── .gitignore
├── CITATION.cff
├── notebooks/
│   └── Air_Quality_Intelligence.ipynb
└── reports/
    ├── interactive_figures/
    │   ├── index.html
    │   └── individual Plotly figure pages
    ├── figures/
    │   └── project_summary_poster.png
    ├── model_leaderboard.csv
    ├── sensor_failure_results.csv
    ├── walk_forward_cv_results.csv
    └── notebook_report.html (if generated)
```

## Publish the interactive gallery

The repository includes a GitHub Actions workflow that deploys `docs/` to GitHub Pages. After creating the repository and pushing the `main` branch, open **Settings → Pages** and set the build and deployment source to **GitHub Actions**. The workflow will publish the interactive figure gallery and the static notebook report.

## Run the notebook

The notebook was originally developed for Google Colab and downloads the UCI dataset from the source URL in the notebook. To run it locally:

```bash
git clone <your-repository-url>
cd air-quality-intelligence
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

Open `notebooks/Air_Quality_Intelligence.ipynb` from JupyterLab. The notebook contains saved outputs, but running the cells is required to recreate the interactive `ipywidgets` controls and regenerate the export files. The original notebook's setup cell also installs Plotly and ipywidgets.

## Reproducibility and evaluation notes

- The split is chronological rather than random. The training period ends at `2005-01-29 06:00`, and the test period begins at `2005-01-29 07:00`.
- Preprocessing is placed inside model pipelines so that imputation and scaling are fitted on the relevant training data.
- Model selection is based on training-period walk-forward cross-validation. The final chronological holdout is kept separate for the reported final evaluation.
- The prediction task uses contemporaneous sensor measurements. A forecasting claim would require a defined future horizon and lagged inputs, which are outside the current experiment.

## Limitations and next steps

The dataset represents a single monitoring station and an older measurement period. The evaluation therefore says what happened on this particular later time block; it does not prove that the same performance will transfer to another city, station, sensor hardware, or time period. The next useful step would be external validation on another station or a later independent dataset. A separate forecasting experiment could also be designed by shifting the target forward and defining a prediction horizon.

## Acknowledgements

The data comes from the [UCI Machine Learning Repository — Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality). Please refer to the dataset page for its original description and citation details.

---

*Prepared as a project portfolio write-up. The wording is intentionally direct and reflective of the decisions made in the notebook, rather than presenting the work as a formal published study.*
