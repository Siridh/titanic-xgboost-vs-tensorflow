# Comparative Analysis of XGBoost and TensorFlow Models on the Titanic Dataset

MSc Data Science dissertation (MA981), University of Essex, 2026.
Supervisor: Alexei Vernitski

## Overview

Should you use gradient-boosted trees or deep neural networks for structured, tabular data? This project compares **XGBoost** and **TensorFlow/Keras** on the Kaggle [Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) dataset.

Both models use the **same feature-engineering pipeline**, so any difference in performance comes from the learning algorithm rather than the input data. The project also reviews the systems literature behind both frameworks (XGBoost's sparsity-aware split finding and column-block design, and TensorFlow's dataflow graph and automatic differentiation).

## Feature Engineering (14 predictors)

- **Title extraction** from passenger names using regex, with rare titles grouped together
- **Family features:** `FamilySize` and an `IsAlone` flag
- **Cabin deck** parsed from the cabin code (`Unknown` where missing)
- **Imputation:** Age by Title/Pclass median, Fare by Pclass median, Embarked by mode
- **Derived features:** `FarePerPerson`, `AgeBin`, quartile-based `FareBin`
- **Encoding:** label encoding of categorical features

## Models

| | XGBoost | TensorFlow / Keras |
|---|---|---|
| Type | Regularised gradient-boosted trees | Feed-forward neural network |
| Key settings | Max depth 4, learning rate 0.03, row/column subsampling 0.8, L1/L2 regularisation, early stopping | Batch normalisation, 30% dropout, Adam, ReduceLROnPlateau, early stopping |
| Input | Unscaled encoded features | Standardised features |
| Validation | 80/20 stratified split + 5-fold stratified CV | 80/20 stratified split |

All runs use a fixed random seed (42).

## Results

| Model | Validation accuracy |
|---|---|
| TensorFlow/Keras | 83.80% |
| XGBoost (single split) | 80.45% |
| XGBoost (5-fold CV) | 83.50% (± 0.0138) |

- TensorFlow produced fewer false negatives (18 vs 23), so it was better at identifying actual survivors.
- XGBoost feature importance ranked **Sex (0.41)** and **Pclass (0.12)** as the strongest predictors, matching the "women and children first" evacuation history.
- On a small, feature-engineered tabular dataset, gradient-boosted trees remained competitive and held the edge on training efficiency, interpretability and robustness with limited data. TensorFlow offers more flexibility for larger or more complex data.

**Limitations:** results come from a single run with a fixed seed. Future work includes multi-seed runs, statistical significance testing and a wider hyperparameter search.

## Repository Structure

```
.
├── titanic_model.py         # XGBoost pipeline
├── titanic_tensorflow.py    # TensorFlow/Keras pipeline
├── requirements.txt
├── README.md
└── MA981_Dissertation.pdf   # Full report (optional)
```

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/Siridh/titanic-xgboost-vs-tensorflow.git
   cd titanic-xgboost-vs-tensorflow
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download `train.csv` and `test.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/titanic/data) and place them in the project folder.
4. Run each pipeline:
   ```bash
   python titanic_model.py
   python titanic_tensorflow.py
   ```
   Each script writes a `submission.csv` in Kaggle's format.

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, TensorFlow/Keras

## Author

**Siri Dambla Harish**
MSc Data Science, University of Essex
[LinkedIn](https://linkedin.com/in/siri-d-h-09ab41229)
