# Question 3: Predictive BI Modelling

The objective of this phase is to build and compare two binary classification models to predict whether an individual's annual income exceeds $50K (the target variable, encoded as 1) or not (encoded as 0). The comparison is based on BI-relevant metrics, followed by a managerial interpretation considering operational trade-offs.

## (a) Build and Compare Two Predictive Models

Two distinct models were selected for comparison: **Logistic Regression** and **Random Forest Classifier**. Logistic Regression serves as a highly interpretable baseline, while Random Forest is a more complex, high-performance ensemble method.

### 1. Data Preparation for Modeling

Before training, the cleaned dataset from the previous phase required further preparation:

1.  **Feature Encoding:** All categorical features (e.g., `workclass`, `occupation`) were converted into a numerical format using **One-Hot Encoding**.
2.  **Feature Scaling:** All numerical features (e.g., `age`, `hours-per-week`) were scaled using the **StandardScaler** to ensure all features contribute equally to the model training process.
3.  **Data Split:** The dataset was split into training (80%) and testing (20%) sets to evaluate the models on unseen data.

The entire process was encapsulated within a scikit-learn `Pipeline` to ensure a robust and reproducible workflow.

### 2. Predictive Modeling Workflow

The following diagram illustrates the end-to-end workflow for the predictive modeling task:

![Predictive Modeling Workflow Diagram](q3_workflow.png)

### 3. Model Implementation and Results

The models were trained and evaluated on the test set. The key metrics for comparison are **Area Under the Curve (AUC)**, **Precision**, and **Recall**.

| Metric | Description | BI Relevance |
| :--- | :--- | :--- |
| **AUC** | Measures the model's ability to distinguish between the positive and negative classes. | Overall model quality and discriminative power. |
| **Precision** | The proportion of positive predictions that were actually correct (True Positives / (True Positives + False Positives)). | Crucial for minimizing wasted resources (e.g., marketing to individuals incorrectly predicted as high-income). |
| **Recall** | The proportion of actual positive cases that were correctly identified (True Positives / (True Positives + False Negatives)). | Crucial for maximizing opportunities (e.g., identifying all potential high-income clients for a premium product). |

The results of the model evaluation are summarized in the table below:

| Model | Accuracy | AUC | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 0.8560 | **0.9096** | 0.7388 | 0.6224 |
| **Random Forest** | **0.8611** | 0.9093 | **0.7511** | **0.6333** |

## (b) Evaluate Performance using BI-Relevant Metrics

The **Random Forest** model shows a slight edge in overall performance, achieving a higher **Accuracy** (0.8611 vs. 0.8560), **Precision** (0.7511 vs. 0.7388), and **Recall** (0.6333 vs. 0.6224). The **Logistic Regression** model, however, has a marginally higher **AUC** (0.9096 vs. 0.9093).

### Confusion Matrix Analysis

The confusion matrix provides a granular view of the model's errors, which is critical for calculating misclassification costs.

| Model | True Negative (TN) | False Positive (FP) | False Negative (FN) | True Positive (TP) |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 4595 | 345 | 592 | 976 |
| **Random Forest** | 4611 | 329 | 575 | 993 |

## (c) Managerial Interpretation and Model Preference

The choice of the preferred model for a real financial institution depends on balancing **operational trade-offs** such as fairness, interpretability, and misclassification costs.

### Operational Trade-offs

1.  **Interpretability vs. Performance:**
    *   **Logistic Regression** is highly interpretable. The coefficients can be directly translated into business rules (e.g., "An increase in `education-num` by one unit increases the odds of high income by X%"). This transparency is vital for regulatory compliance and building trust in automated systems.
    *   **Random Forest** is a "black-box" model. While it offers slightly better performance, explaining *why* a specific individual was classified as high-income is significantly harder.

2.  **Misclassification Costs:**
    A simple cost model is applied:
    *   **Cost of False Negative (FN):** Missing a high-income individual (e.g., lost opportunity for a premium product) is assumed to be **5 units**.
    *   **Cost of False Positive (FP):** Incorrectly flagging a low-income individual (e.g., wasted marketing effort) is assumed to be **1 unit**.

| Model | Misclassification Cost (FN x 5 + FP x 1) |
| :--- | :--- |
| **Logistic Regression** | (592 x 5) + (345 x 1) = **3305** |
| **Random Forest** | (575 x 5) + (329 x 1) = **3204** |

### Preferred Model

Based on the analysis, the **Random Forest** model is preferred for its superior performance across most metrics and its lower calculated misclassification cost.

> **Random Forest is the preferred model** for this BI task. It demonstrates a better ability to correctly identify high-income individuals (higher Recall) while maintaining a high level of Precision, leading to a lower overall operational cost (3204 vs. 3305).

However, a strong case can be made for **Logistic Regression** if **interpretability** and **regulatory transparency** are the paramount concerns, such as in a credit scoring system where a clear, auditable reason for a decision is legally required. In such a scenario, the marginal loss in performance (cost increase of 101 units) may be an acceptable trade-off for the enhanced transparency.

---
## Code Implementation

The full Python implementation for this analysis is available in the accompanying file `q3_predictive_modeling.py`.

\`\`\`python
# Full code is in q3_predictive_modeling.py
# ... (imports and data loading)

# ... (preprocessing and model pipelines)

# ... (evaluation function)

# --- Run Evaluation ---
log_reg_metrics = evaluate_model(y_test, y_pred_log_reg, y_proba_log_reg, "Logistic Regression")
rf_metrics = evaluate_model(y_test, y_pred_rf, y_proba_rf, "Random Forest")

# ... (comparison table generation)
\`\`\`
