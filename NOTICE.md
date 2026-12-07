# Notice

This repository is an academic and portfolio project created by Artem Okhten.

The project was developed for coursework at Florida Institute of Technology.

## Data

This project uses the Parking Birmingham dataset from the UCI Machine Learning Repository.

- Title: Parking Birmingham
- Creator: Daniel H. Stolfi (2019)
- Source: https://archive.ics.uci.edu/dataset/482/parking+birmingham
- DOI: https://doi.org/10.24432/C51K5Z
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/

The data were collected from the Birmingham City Council open-data feed. The UCI dataset page states that the original Birmingham City Council data are published under the UK Open Government Licence (OGL).

The dataset is included in this repository as project-1-dataset-parking+birmingham.zip. It is the course's copy of the UCI zip archive and holds one CSV file. The notebook reads it from the repository root, so it runs right after cloning. All cleaning and filtering happen inside the notebook.

The MIT License of this repository covers the code and text in this repository. It does not cover the dataset. The dataset remains under CC BY 4.0.

## Trained Models

Trained model weights are not included in this repository. The notebook trains them and caches them locally in an artifacts/ folder when it is run. That folder is not included.

## Academic Integrity

This repository is shared for portfolio, learning, and reproducibility purposes.

Please do not submit this project, report, slides, notebook, or code as your own academic work.

## Disclaimer

The models in this repository are experimental deep learning models trained on 2016 data from car parks in one city.

They are not a parking guidance or traffic management system and should not be used for real operational decisions.

Their prediction intervals can be overconfident when inputs are degraded or conditions change.
