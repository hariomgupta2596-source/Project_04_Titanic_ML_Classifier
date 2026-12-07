# Project 04: First Machine Learning Classifier — Titanic Survival Prediction

Supervised Machine Learning classification project predicting Titanic passenger survival (`survived`: `0` = No, `1` = Yes) using a **Decision Tree Classifier** built with Python, Pandas, NumPy, Matplotlib, Seaborn, and Scikit-Learn.

## Dataset & Method

- **Source:** Seaborn built-in Titanic dataset (`891` original rows → `714` rows after removing missing values)
- **Features (`4`):** `pclass`, `sex` (`female = 1`, `male = 0`), `age`, `fare`
- **Split:** 80/20 stratified train-test split (`random_state=42`: `571` training records, `143` testing records)
- **Model:** Decision Tree Classifier (`max_depth=4`), compared against a majority-class baseline and evaluated across tree depths `1–12`

## Key Results

- **Baseline Accuracy:** `59.4%`
- **Depth-4 Decision Tree Accuracy:** `79.7%`
- **Best Tested Depth Accuracy:** `81.1%` (at `max_depth=3`)
- **Confusion Matrix (Depth-4):** `[[72, 13], [16, 42]]` (`72` TN, `13` FP, `16` FN, `42` TP)
- **Feature Importance (Depth-4):**
  - `sex`: `0.545`
  - `pclass`: `0.235`
  - `age`: `0.138`
  - `fare`: `0.082`

> **Note:** Feature importance scores are model-specific and do not imply causal effects. Evaluating multiple depths on the same test split shows how deeper trees can overfit (`train` accuracy rises while `test` accuracy plateaus or drops).

## Visualizations

### Confusion Matrix
![Confusion Matrix](Confusion_Matrix.png)

### Overfitting Analysis (Tree Depth 1–12)
![Overfitting Analysis](Overfitting_Analysis.png)

## Tools & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Jupyter Notebook

## Repository Contents

- `Project_04_Titanic_ML_Classifier.ipynb` — Main Jupyter Notebook covering data preparation, baseline comparison, Decision Tree training, evaluation, depth/overfitting analysis, and feature importance
- `Confusion_Matrix.png` — Confusion matrix visualization for the depth-4 Decision Tree model
- `Overfitting_Analysis.png` — Train vs. test accuracy curve across tree depths `1–12`
- `Project_04_Summary.pdf` — Concise project summary report

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/hariomgupta2596-source/Project_04_Titanic_ML_Classifier.git
   cd Project_04_Titanic_ML_Classifier
   ```
2. Install the required packages:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook Project_04_Titanic_ML_Classifier.ipynb
   ```
