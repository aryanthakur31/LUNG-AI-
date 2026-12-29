# LUNG AI — Educational Dataset Classifier

A school AI project demonstrating a machine-learning workflow on a labelled tabular CSV dataset.

> **Important:** This is an educational demonstration, not a medical device. It does not diagnose lung cancer, estimate clinical risk, or replace medical assessment. Model scores describe fit to the supplied dataset labels only.

## Project structure

```text
LUNG-AI/
├── app.py
├── train_model.py
├── requirements.txt
├── dataset/                 # Put the CSV here; ignored by Git
├── model/                   # Trained model saved here; ignored by Git
└── reports/                 # Evaluation outputs; ignored by Git
```

## Setup in VS Code

1. Install Python 3.11 (64-bit) and Git.
2. Open this folder in VS Code.
3. Open Terminal → New Terminal.
4. Create and activate a virtual environment:

   **Windows PowerShell**
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt:
   ```bat
   .venv\Scripts\activate.bat
   ```

5. Install dependencies:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Place `Lung Cancer dataset.csv` inside `dataset/`.
7. Train and evaluate:
   ```bash
   python train_model.py
   ```
8. Start the application:
   ```bash
   streamlit run app.py
   ```

## Method

- Separates predictors from `LUNG_CANCER`.
- Uses a stratified train/test split.
- Preprocesses numeric and categorical fields in a scikit-learn pipeline.
- Compares Logistic Regression, Decision Tree, Random Forest, Extra Trees and SVM.
- Selects the model using macro F1 on the held-out test split.
- Saves the fitted pipeline and evaluation reports.

## Data and responsible use

The raw CSV and locally trained model are excluded from Git by default. Before publishing any dataset, verify its source, licence, privacy status and permission to redistribute it. Do not use real patient information in the demo.

The dataset's labels, collection method, representativeness and clinical validity must be independently verified. A good test score on this dataset does not establish real-world medical performance.
