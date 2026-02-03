# Sampling Assignment – Credit Card Fraud Detection

## Objective
The objective of this assignment is to understand the importance of sampling techniques in handling highly imbalanced datasets and to analyze how different sampling strategies affect the performance of various machine learning models.

---

## Dataset
- **Name:** Credit Card Fraud Detection Dataset  
- **Source:** Provided GitHub repository  
- **Target Variable:** `Class`  
  - `0` → Non-Fraud  
  - `1` → Fraud  

The dataset is highly imbalanced, which makes sampling techniques necessary to improve model performance.

---

## Sampling Techniques Used
The following five sampling techniques were applied to balance the dataset:

1. **Sampling1:** Random Over Sampling  
2. **Sampling2:** SMOTE (Synthetic Minority Oversampling Technique)  
3. **Sampling3:** Random Under Sampling  
4. **Sampling4:** SMOTE-ENN  
5. **Sampling5:** SMOTE-Tomek  

---

## Machine Learning Models Used
Five different machine learning models were trained and evaluated:

- **M1:** Logistic Regression  
- **M2:** Decision Tree Classifier  
- **M3:** Random Forest Classifier  
- **M4:** Naive Bayes  
- **M5:** K-Nearest Neighbors (KNN)  

---

## Accuracy Results (%)

| Model | Sampling1 | Sampling2 | Sampling3 | Sampling4 | Sampling5 |
|------|----------|----------|----------|----------|----------|
| M1 | 93.14 | 93.14 | 25.00 | 93.52 | 93.14 |
| M2 | 99.35 | 97.06 | 75.00 | 97.95 | 97.71 |
| M3 | 100.00 | 99.35 | 50.00 | 99.66 | 99.35 |
| M4 | 75.82 | 72.55 | 25.00 | 73.72 | 72.55 |
| M5 | 96.41 | 94.44 | 25.00 | 97.61 | 94.44 |

---

## Best Sampling Technique for Each Model

| Model | Best Sampling | Accuracy (%) |
|------|--------------|-------------|
| M1 | Sampling4 (SMOTE-ENN) | 93.52 |
| M2 | Sampling1 (Random Over Sampling) | 99.35 |
| M3 | Sampling1 (Random Over Sampling) | 100.00 |
| M4 | Sampling1 (Random Over Sampling) | 75.82 |
| M5 | Sampling4 (SMOTE-ENN) | 97.61 |

---

## Conclusion
Sampling techniques play a crucial role in improving model performance on imbalanced datasets. The optimal sampling method varies depending on the machine learning model, highlighting the importance of selecting an appropriate sampling strategy for each classifier.

---

## Files in Repository
- `sampling_assignment.py` – Main Python code  
- `final_accuracy_table.csv` – Accuracy results for all models and sampling techniques  
- `best_sampling_per_model.csv` – Best sampling technique for each model  
- `README.md` – Project documentation  

---

## Tools & Libraries
- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Imbalanced-learn  

---

## Author
**Bhavuk Mahajan**

---

