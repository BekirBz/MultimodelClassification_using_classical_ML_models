# Multimodel Classification Using Classical Machine Learning Models

## Project Overview
This project evaluates and compares the performance of classical machine learning models across multiple datasets using **scikit-learn**. Implementations were conducted in the **ROS (Robot Operating System)** environment, with steps including preprocessing, feature engineering, model training, and performance evaluation.

The models tested include:
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Linear Support Vector Machine (SVM)

## Datasets
1. **Fruit Dataset**
   - Binary classification: Apple vs. Orange
   - Features: Weight, Sphericity, Color
   - Size: 69 records

2. **Iris Dataset**
   - Multiclass classification: Setosa, Versicolor, Virginica
   - Features: Sepal length, Sepal width, Petal length, Petal width
   - Size: 150 records

3. **Breast Cancer Dataset**
   - Binary classification: Benign vs. Malignant tumors
   - Features: 10 real-valued cell nucleus characteristics
   - Size: 569 records

4. **Penguin Dataset**
   - Binary classification: Adelie vs. Gentoo
   - Features: Culmen length, Culmen depth
   - Size: Various species records

---

##️ Methodology

### 1. Data Preprocessing
- Missing values handled with `dropna()`.
- Decimal formats standardized (`str.replace(',', '.')`).
- Labels encoded numerically (e.g., `{'Apple': 0, 'Orange': 1}`).
- Normalization and standardization applied where necessary.

### 2. Data Splitting
- Train/test split: 80/20 ratio
- `random_state=42` for reproducibility

### 3. Model Selection
- **Logistic Regression** → Fruit dataset
- **KNN, Decision Tree, Random Forest** → Iris dataset
- **SVM (Linear)** → Breast Cancer, Penguin datasets

### 4. Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

---

## Results Summary

| Dataset          | Model(s) Tested                       | Accuracy | Precision | Recall | F1-score | Notes |
|------------------|---------------------------------------|----------|-----------|--------|----------|-------|
| Fruit            | Logistic Regression                   | 86%      | 0.78      | 1.00   | 0.86     | Misclassified 2 oranges as apples |
| Iris             | KNN, Decision Tree, Random Forest     | 100%     | 1.00      | 1.00   | 1.00     | Perfect separability |
| Breast Cancer    | SVM Linear Classifier                  | 90%      | 0.89      | 0.86   | 0.90     | 8 malignant cases missed |
| Penguin          | SVM Linear Classifier                  | 100%     | 1.00      | 1.00   | 1.00     | Strong linear separation |

---

## Key Visualizations
- **Scatter Plots** → Showed class separability for binary tasks
- **Pair Plots** → Highlighted strong clustering in Iris dataset
- **Confusion Matrices** → Used to diagnose classification errors

---

## Requirements
```txt
pandas
numpy
scikit-learn
matplotlib
seaborn
