# Uncertainty-Aware Multi-Horizon Parking Occupancy Forecasting

Deep learning project forecasting car-park occupancy in Birmingham 30 minutes to 3 hours ahead and testing when neural uncertainty estimates can be trusted.

This project was completed at Florida Institute of Technology for MTH 5320 – Deep Learning.

## Repository Description

Deep learning project forecasting Birmingham car-park occupancy 30 minutes to 3 hours ahead with LSTM models and testing quantile, Gaussian, ensemble, MC dropout, and conformal uncertainty under longer horizons, degraded inputs, and temporal shift.

## Project Overview

The goal of this project is to forecast the occupancy rate (occupied spaces divided by capacity) of 28 Birmingham car parks at four horizons: 30 minutes, 1 hour, 2 hours, and 3 hours.

One global network is shared by all car parks and predicts all four horizons in a single forward pass.

The project studies three questions:

- How accurately can a global LSTM forecast occupancy from same-day history and calendar information?
- Does occupancy observed one week earlier help the network beat a strong seasonal baseline?
- Graduate extension: do uncertainty estimates become less confident when the horizon grows, the input degrades, or the time period changes?

## Main Idea

Each car park has its own daily rise and fall. The data audit also showed a strong weekly pattern. A car park's day is 1.7 times closer to the same weekday one week earlier than to the day before.

So the project compares a core LSTM that sees only the current day with a weekly-context LSTM that also sees last week's occupancy.

A useful forecast also needs honest uncertainty. The extension checks whether prediction intervals widen when forecasting gets harder and whether their coverage stays close to the nominal level.

## Data

The dataset is Parking Birmingham from the UCI Machine Learning Repository (Stolfi, 2019).

- Period: October 4 to December 19, 2016
- Raw file: 35,717 readings from 30 car parks
- Readings: roughly every 30 minutes between about 08:00 and 16:30
- Included in this repository as project-1-dataset-parking+birmingham.zip (CC BY 4.0, see [NOTICE.md](NOTICE.md))

The audit removed 216 exact duplicate rows. Their largest cluster falls on the night British Summer Time ended. Occupancy rates were clipped to the range 0 to 1 and placed on a 30-minute grid. Car parks with fewer than 28 training days were excluded, which leaves 28 car parks.

The split is chronological:

- Training: October 4 to November 25
- Validation: November 26 to December 8
- Test: December 9 to December 19

## Models

At each step the LSTM receives the occupancy rate, an observation mask, and the time of day. A weekday one-hot vector and a learned facility embedding are added as context.

- Core LSTM: same-day history and calendar features
- Weekly-context LSTM (final model): the same network plus occupancy one week earlier, with the history window shortened to one hour
- MLP: the same inputs with fully connected layers

Baselines:

- Persistence
- Seasonal naive (same slot one week earlier)
- Training profile (training-period mean for each car park, weekday, and slot)
- Lag-7 + level (last week's curve shifted to today's level)
- Ridge regression on the core and weekly inputs

The core LSTM was tuned through 13 controlled one-factor series, each option with 3 seeds.

## Uncertainty Methods

All methods keep the final architecture.

- Quantile LSTM trained with a custom pinball loss
- Mask-aware quantile LSTM, trained on randomly degraded inputs
- MC dropout, using the same network retrained with dropout 0.2 (the tuned model uses none)
- Gaussian LSTM
- Deep ensemble of five Gaussian LSTMs
- Conformalized quantile regression (CQR), calibrated on the validation period. That period was also used for model selection, so this is post-hoc calibration without a finite-sample coverage guarantee.
- Static residual intervals as a baseline that cannot react to the input

Three conditions are tested: longer horizons, degraded test inputs (missing readings or added noise), and the shift from validation to the pre-Christmas test period.

## Evaluation

Point forecasts are scored with MAE and RMSE by horizon. Model differences are tested with a paired cluster bootstrap over facility-days.

Probabilistic forecasts are scored with pinball loss, interval coverage, interval width, interval score, and calibration curves.

Every model was frozen before the test period was opened. No test result changed a model or a modeling decision. The test period has 2,623 forecast origins from 291 facility-days.

## Main Findings

1. Tuning lowered the core LSTM's validation MAE by 11%, from 0.0320 to 0.0284.

2. Information mattered more than architecture. Adding last week's occupancy lowered the validation MAE from 0.0284 to 0.0258. A shorter one-hour history then brought the final model to 0.0255. With core inputs, the MLP and the LSTM were tied (0.0285 and 0.0284).

3. The final model did not win on the test period. The weekly LSTM reached a test MAE of 0.0330. Lag-7 + level reached 0.0303, ridge on the weekly inputs 0.0302, and persistence 0.0950.

4. A post-hoc diagnosis points mainly to missing week-earlier data. 21.1% of test origins had at least one of last week's values replaced by a fallback, against 1.8% in validation. On these origins the weekly LSTM's MAE was 0.0485, against 0.0363 for the core LSTM. Even on test origins with complete weekly data, the weekly LSTM still trailed lag-7 + level by 0.0016.

5. Learned predictive distributions handle longer horizons. From 30 minutes to 3 hours, the quantile LSTM's error grew 3.1 times, its 80% intervals widened 2.8 times, and coverage moved only from 0.77 to 0.76. MC dropout widened only 1.1 times, and its coverage fell to 0.45 at 3 hours.

6. Uncertainty does not grow by itself when inputs degrade. With half of the readings removed, the standard quantile LSTM's 80% intervals covered only 44% of outcomes, while the mask-aware model's covered 77%. Under strong noise (standard deviation 0.1), which the mask cannot flag, the mask-aware model fell to 47%.

7. Every method lost 4 to 8 points of 80% interval coverage from validation to test. Post-hoc conformal calibration did not survive the shift (0.80 on validation, 0.76 on test).

8. Interval width still ranks forecasts by difficulty. The quantile LSTM's widest 20% of forecasts had six times the error of its narrowest 20%.

## Files in This Repository

- MTH5320_Project1.ipynb: the main notebook with the code, outputs, plots, and written analysis
- project-1-dataset-parking+birmingham.zip: the Parking Birmingham dataset, read by the notebook from the repository root
- report/: the report source (main.tex, sections/, tables/, figures/), the notebook code printed in the appendix and its listings setup (code/), and the compiled report MTH5320_Project1_Report.pdf
- presentation/: the slide source (slides.tex, figures/) and the compiled slides MTH5320_Project1_Slides.pdf
- README.md: this overview
- NOTICE.md: data attribution, academic integrity note, and disclaimer
- LICENSE: the MIT License
- .gitignore: rules that keep LaTeX build files, Python and Jupyter caches, and local data and cache folders out of Git

## How to View the Project

The easiest way to review the project is to read the report: [report/MTH5320_Project1_Report.pdf](report/MTH5320_Project1_Report.pdf).

The slides give a short summary: [presentation/MTH5320_Project1_Slides.pdf](presentation/MTH5320_Project1_Slides.pdf).

The notebook [MTH5320_Project1.ipynb](MTH5320_Project1.ipynb) can be opened directly on GitHub. It contains the code, outputs, plots, and written analysis.

To rerun the notebook locally, open it from the repository root in Jupyter Notebook or JupyterLab and run the cells in order.

To rebuild the PDFs, compile report/main.tex from inside the report folder and presentation/slides.tex from inside the presentation folder with pdfLaTeX. Run the report build three times and the slides build twice so the table of contents, page numbers, and cross-references are filled in. No BibTeX run is needed. The builds write main.pdf and slides.pdf next to the source files.

Rerunning the notebook shows every figure and table inline. It does not rewrite the files in report/figures, report/tables, or presentation/figures. The builds use the copies in this repository.

## Reproducibility Notes

This repository is mainly shared as an academic and portfolio project.

To fully rerun the notebook, the user may need to install NumPy, pandas, Matplotlib, PyTorch, scikit-learn, SciPy, and joblib. The results were produced with Python 3.14 and PyTorch 2.14.

The dataset is included as project-1-dataset-parking+birmingham.zip. It is the course's copy of the UCI zip archive and holds one CSV file. The notebook reads it from the repository root, so it runs right after cloning.

Trained weights are not included. The notebook caches every trained network in an artifacts/ folder. That folder is not included and is rebuilt on a run. Training all networks from scratch takes about an hour on a 4-core laptop CPU. All runs are seeded.

## Important Notes

This is an academic deep learning project.

The models are not a parking guidance system. They were trained and tested on 28 car parks in one city in autumn 2016.

## Limitations

There are several limitations:

- The data cover eleven weeks, one city, and daytime hours only.
- The test period is only 11 days.
- The project uses one chronological split and three seeds per configuration.
- The validation period was used for tuning, model selection, and calibration, so validation scores are optimistic.
- The input corruptions are synthetic. Real sensor outages are bursty.
- There are no holiday, event, or weather features.

## License

This project is licensed under the MIT License.

The dataset is not covered by this license. It stays under CC BY 4.0. See [NOTICE.md](NOTICE.md).
