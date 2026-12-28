# PostureSense — Human Activity & Postural Transition Recognition

A machine learning project that uses smartphone accelerometer and gyroscope sensor data to recognize human activities and postural transitions across 12 activity classes.

## Project Overview

Understanding human movement through wearable and smartphone sensors can support applications in activity monitoring, movement analysis and context-aware systems.

**PostureSense** explores how machine learning can classify everyday physical activities and transitions using motion sensor measurements.

The project compares Logistic Regression, Random Forest and XGBoost, applies subject-grouped cross-validation, optimizes model parameters and evaluates the final model on the official test dataset.

> This is an activity-recognition research project, not a medical posture assessment or diagnostic system.

## Key Results

| Metric | Final XGBoost |
|---|---:|
| Test Accuracy | **93.39%** |
| Weighted Precision | 93.46% |
| Weighted Recall | 93.39% |
| Weighted F1-score | 93.37% |
| Macro F1-score | **86.33%** |

The final model correctly classified 93.39% of observations in the official test dataset.

## Dataset

**Dataset:** [Human Activities and Postural Transitions (HAPT)](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions)

**Source:** UCI Machine Learning Repository

The dataset contains smartphone accelerometer and gyroscope measurements collected from participants performing different activities.

| Dataset characteristic | Details |
|---|---:|
| Total observations | 10,929 |
| Training observations | 7,767 |
| Test observations | 3,162 |
| Extracted features | 561 |
| Activity classes | 12 |

### Activity Classes

**Basic activities**
- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

**Postural transitions**
- Stand to Sit
- Sit to Stand
- Sit to Lie
- Lie to Sit
- Stand to Lie
- Lie to Stand

## Methodology

### 1. Data Understanding and Exploratory Analysis
- Examined dataset structure, feature dimensions and activity labels.
- Analyzed activity distribution and participant representation.
- Explored feature distributions and correlations.

### 2. Data Preprocessing
- Loaded the predefined training and testing datasets.
- Applied feature scaling for Logistic Regression.
- Used zero-based class labels for XGBoost compatibility.
- Kept the official train/test split.

### 3. Model Development

Three classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

### 4. Model Comparison

| Model | Test Accuracy | Weighted F1 | Macro F1 |
|---|---:|---:|---:|
| Logistic Regression | 94.21% | 94.20% | 84.52% |
| Random Forest | 91.18% | 91.12% | 81.15% |
| XGBoost | 92.69% | 92.67% | 85.12% |
| **Tuned XGBoost** | **93.39%** | **93.37%** | **86.33%** |

Logistic Regression achieved the highest accuracy among the initial models. Tuned XGBoost achieved the strongest macro F1-score in the reported test evaluation.

### 5. Subject-Grouped Cross-Validation

GroupKFold cross-validation was used to evaluate generalization across participants rather than randomly splitting individual observations.

| Model | Mean Accuracy | Mean Macro F1 |
|---|---:|---:|
| Logistic Regression | 92.71% | 84.04% |
| Random Forest | 89.24% | 79.18% |
| XGBoost | 91.17% | 84.63% |
| **Tuned XGBoost** | **91.65%** | **85.41%** |

The tuned XGBoost model improved macro F1 from 84.63% to 85.41% compared with the original XGBoost configuration.

### 6. Hyperparameter Optimization

RandomizedSearchCV was used with GroupKFold cross-validation to tune XGBoost.

Selected parameters:

- Number of estimators: 171
- Maximum depth: 5
- Learning rate: 0.1386
- Subsample: 0.9197
- Column sampling: 0.8749

The tuned model was subsequently evaluated using five-fold subject-grouped cross-validation.

## Model Evaluation and Findings

### Class-Level Performance

| Activity | F1-score |
|---|---:|
| Walking | 94.82% |
| Walking Upstairs | 91.75% |
| Walking Downstairs | 94.19% |
| Sitting | 91.35% |
| Standing | 92.85% |
| Laying | 100.00% |
| Stand to Sit | 88.37% |
| Sit to Stand | 86.96% |
| Sit to Lie | 81.25% |
| Lie to Sit | 69.39% |
| Stand to Lie | 79.59% |
| Lie to Stand | 65.38% |

### Key Findings

1. The model performed strongly on basic activities, with all six achieving F1-scores above 91%.
2. Laying achieved an F1-score of 100% on the test dataset.
3. Lie to Stand was the most challenging class, with an F1-score of 65.38%.
4. Transition classes had fewer test observations, making their performance estimates less stable.
5. The difference between weighted F1 and macro F1 highlights variation in performance across activity classes.

### Feature Importance

The top features identified by the final XGBoost model included:

| Feature | Importance |
|---|---:|
| tGravityAccMag-Energy-1 | 0.142553 |
| tBodyAccMag-Energy-1 | 0.084906 |
| fBodyAccJerkMag-Max-1 | 0.055836 |
| fBodyGyro-BandsEnergyOld-13 | 0.041713 |
| tGravityAcc-Mean-1 | 0.032148 |

Gravity-related acceleration, body acceleration magnitude and gyroscope-derived measurements were prominent among the model's important features.

Feature importance describes the fitted model's predictive use of features; it does not establish causation.


## Visualizations

### Confusion Matrix

![Confusion Matrix](reports/confusion_matrix.png)

### Feature Importance

![Feature Importance](reports/feature_importance.png)


**Evaluation note:** The official test set was examined during earlier model comparisons and development. Therefore, the reported test results should not be interpreted as a completely untouched final holdout estimate.

## Prediction Demonstration

A reusable Python prediction script was developed in `src/predict.py`.

The script:
- Loads the saved XGBoost model.
- Accepts 561 sensor feature values.
- Predicts one of the 12 activity classes.
- Converts the predicted class into its activity name.

A demonstration using one sample from each activity class produced **11 correct predictions out of 12 (91.67%)**.

This small demonstration is separate from the full test-set evaluation.

## Project Structure

```text
posturesense/
│
├── data/
│   ├── features.txt
│   ├── activity_labels.txt
│   ├── features_info.txt
│   └── README.txt
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_comparison.ipynb
│   ├── 06_xgboost_model.ipynb
│   ├── 07_hyperparameter_tuning.ipynb
│   ├── 08_hyperparameter_optimization.ipynb
│   └── 09_final_model.ipynb
│
├── src/
│   └── predict.py
│
├── models/
│   ├── posturesense_xgboost.pkl
│   └── activity_labels.csv
│
├── reports/
│   ├── final_classification_report.csv
│   ├── feature_importance.csv
│   └── top_10_feature_importance.csv
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/saniyasayyad45/AI-Based-Human-Activity-Recognition.git
cd AI-Based-Human-Activity-Recognition
cd posturesense
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the HAPT dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions).

Extract the archive and place the `Train`, `Test` and `RawData` directories, along with the dataset metadata files, inside `data/`.

### 5. Run the prediction script

```bash
python src/predict.py
```

The prediction script expects the saved model and activity-label files in the `models/` directory.

## Limitations and Future Improvements

- Transition classes have fewer observations than basic activity classes.
- Some transitions are difficult to distinguish due to similar sensor patterns.
- The prediction script currently accepts preprocessed 561-feature sensor inputs; it does not directly process live smartphone sensor streams.
- Further work could explore class-weighting strategies, resampling, temporal models and more extensive participant-level validation.
- A future extension could integrate live sensor data through a mobile or wearable interface.

## Technologies Used

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · XGBoost · Jupyter Notebook · Git

## Author

**Saniya Sayyad**

GitHub: [@saniyasayyad45](https://github.com/saniyasayyad45)

---

*Built as a machine learning project exploring human activity and postural-transition recognition using smartphone sensor data.*