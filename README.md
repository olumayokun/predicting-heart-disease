# Predicting Heart Disease - Kaggle Playground Series S6E2

This repository contains my solution for the [Kaggle Playground Series - Season 6, Episode 2](https://www.kaggle.com/competitions/playground-series-s6e2/overview) competition. The objective of this project is to predict the presence of heart disease based on various clinical features.

## Dataset
The dataset includes both categorical and numerical health metrics.
- **Numerical Features**: Age, Blood Pressure (BP), Cholesterol, Max Heart Rate (Max HR), ST depression, Number of vessels fluro.
- **Categorical Features**: Sex, Chest pain type, Fasting Blood Sugar (FBS over 120), EKG results, Exercise angina, Slope of ST, Thallium.
- **Target Variable**: `Heart Disease` (Mapped to 0 for Absence, 1 for Presence).

## Approach and Methodology

### 1. Data Preprocessing
The project implements a robust preprocessing pipeline using `scikit-learn`:
- **Categorical Data**: Encoded using `OneHotEncoder` to properly handle non-ordinal categories.
- **Numerical Data**: Scaled appropriately using `StandardScaler` to ensure the neural network processes feature magnitudes proportionately.
- **Data Splitting**: Used a stratified split (`train_test_split` with `stratify=y`) to maintain class balance between training and validation sets.

### 2. Modeling
A Deep Learning approach was taken using **TensorFlow/Keras**:
- **Architecture**: A neural network trained on the processed and normalized tabular data.
- **Training**: 
  - Trained for up to 200 epochs using a batch size of 64.
  - Implemented `EarlyStopping` (patience=5, min_delta=0.001) to prevent overfitting and restore the best model weights based on validation loss.

## Repository Structure
- `project.ipynb`: The primary Jupyter Notebook containing exploratory data analysis, data preprocessing, and model training.
- `data/`: Directory containing the project datasets. Tracked using Git LFS due to file sizes. Includes `train.csv`, `test.csv`, and `sample_submission.csv`.
- `submission.csv`: Generated predictions ready for Kaggle evaluation.

## Requirements
* Python 3.x
* Data manipulation & ML: `pandas`, `scikit-learn`
* Deep Learning: `tensorflow` / `keras`
* Data Visualization: `matplotlib`
* Jupyter Notebook

## Running the Project
1. Clone the repository and fetch the LFS data files:
   ```bash
   git clone <repository_url>
   git lfs pull
   ```
2. Open `project.ipynb` in your preferred Jupyter environment to step through the pipeline and generate new submissions.
