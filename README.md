#  Breast Cancer Classification using Decision Tree

A machine learning project to classify breast cancer tumors as **malignant** or **benign** using Decision Tree algorithm with two different criteria: **Entropy** and **Gini**.

---

##  Project Overview

This project uses the **Breast Cancer Wisconsin Dataset** from Scikit-learn to build and compare two Decision Tree models.

| Model | Criterion | Max Depth |
|-------|-----------|-----------|
| Model 1 | Entropy (Information Gain) | 3 |
| Model 2 | Gini Impurity | 4 |

---

## Dataset

- **Source:** Scikit-learn built-in dataset (`load_breast_cancer`)
- **Samples:** 569 patients
- **Features:** 30 numerical features
- **Target:** 2 classes → `malignant` / `benign`

---

##  Libraries Used

```python
pandas        # Data manipulation
scikit-learn  # ML models and evaluation
matplotlib    # Visualization
```

---

##  How to Run

```bash


##  Results

### Entropy Model
- Accuracy: ~95%
- Simple tree with depth 3

### Gini Model
- Accuracy: ~95%
- Slightly deeper tree with depth 4




