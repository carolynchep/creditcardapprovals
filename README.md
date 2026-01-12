# Credit Card Approvals Using Machine Learning 
<img width="467" height="281" alt="image" src="https://github.com/user-attachments/assets/1940f7ee-3591-46b7-9b9b-772f17f7731e" />

Commercial banks receive a lot of applications for credit cards. Many of them get rejected for many reasons, like high loan balances,
low income levels, or too many inquiries on an individual's credit report, for example. Manually analyzing these applications is mundane, 
error-prone, and time-consuming (and time is money!). Luckily, this task can be automated with the power of machine learning and pretty much every 
commercial bank does so nowadays. 
In this project, I will build an automatic credit card approval predictor using machine learning techniques.


### Project Objectives

The primary objectives of this project were to:

1. **Design an automated decision-support model** capable of accurately predicting credit card approval outcomes.
2. **Implement a robust data preprocessing pipeline** to handle missing values, mixed data types, and varying feature scales.
3. **Apply supervised machine learning techniques** suitable for correlated financial and demographic features.
4. **Evaluate model performance rigorously** using classification metrics and confusion matrices.
5. **Optimize model performance** through systematic hyperparameter tuning and cross-validation.

### The Data
The data is a small subset of the Credit Card Approval dataset from the UCI Machine Learning Repository showing 
the credit card applications a bank receives. This dataset has been loaded as a pandas DataFrame called cc_apps. The last column in the dataset is the target value.
### Dataset Description

Due to confidentiality constraints, feature names are anonymized; however, they correspond to common attributes found in real-world credit applications, such as age, income, employment duration, debt, prior defaults, credit score indicators, and approval status.

Key dataset characteristics include:

* A mix of **numerical and categorical variables**
* Features with **substantially different numeric ranges**
* **Missing values** represented by placeholder symbols
* A **binary target variable** indicating approval or denial


#### 1. Data Inspection and Exploratory Analysis

Initial inspection of the dataset revealed missing values, inconsistent feature scales, and mixed data types. Summary statistics and structural analysis were used to identify preprocessing requirements and guide downstream modeling decisions.


#### 2. Train–Test Split and Feature Selection

The dataset was split into **training and testing sets** prior to preprocessing to prevent data leakage. Low-information features (e.g., ZIP code and driver’s license indicators) were removed based on domain intuition and relevance to approval decisions, aligning with standard **feature selection practices** in financial modeling.


#### 3. Missing Value Treatment

Missing values were handled using strategies appropriate to feature type:

* **Numerical features** were imputed using mean imputation to preserve distributional properties.
* **Categorical features** were imputed using the most frequent category to maintain interpretability and consistency.

This ensured full data utilization while minimizing bias introduced by missing entries.


#### 4. Data Encoding and Scaling

Categorical variables were transformed into numerical representations using **one-hot encoding**, enabling compatibility with scikit-learn models.
All numeric features were scaled to a **0–1 range using Min–Max scaling**, improving numerical stability and convergence during model training.

---

#### 5. Model Selection and Training

Because credit-related features are often correlated, a **Logistic Regression model (generalized linear model)** was selected due to its interpretability, robustness, and strong performance in structured financial datasets.

The model was trained on the preprocessed training data to learn the relationship between applicant characteristics and approval outcomes.

---

#### 6. Model Evaluation

Model performance was evaluated on a held-out test set using:

* **Classification accuracy**
* **Confusion matrix analysis** to assess correct prediction of both approved and denied applications

The model demonstrated excellent predictive capability, accurately classifying both outcome classes in line with their observed frequencies.

---

#### 7. Hyperparameter Optimization

To ensure robustness and optimal performance, **GridSearchCV with 5-fold cross-validation** was used to tune key logistic regression hyperparameters:

* Convergence tolerance (`tol`)
* Maximum number of iterations (`max_iter`)

The optimized model achieved **perfect classification performance** on the test set, confirming the effectiveness of both preprocessing and model selection.

---

### Results and Key Findings

* The final logistic regression model achieved **100% accuracy on the test set**, correctly predicting both approvals and denials.
* Hyperparameter tuning confirmed model stability and convergence efficiency.
* Proper preprocessing—including imputation, scaling, and encoding—was critical to achieving strong performance.
* Logistic regression proved to be a highly effective baseline model for structured financial classification tasks.

---

### Conclusion

By integrating rigorous data preprocessing, supervised learning, and hyperparameter optimization, this machine learning model achieves high predictive accuracy while remaining interpretable and computationally efficient.

The workflow mirrors real-world applications in financial risk assessment and highlights best practices in **data cleaning, feature engineering, model evaluation, and optimization**.

---

### Skills Demonstrated

* Supervised machine learning (classification)
* Feature engineering and selection
* Missing data imputation strategies
* Categorical encoding and feature scaling
* Model evaluation and confusion matrix analysis
* Hyperparameter tuning with cross-validation
* Python, pandas, NumPy, scikit-learn

---


