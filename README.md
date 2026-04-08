# Berkeley-17.1
In this third practical application assignment, the goal is to compare the performance of the classifiers (k-nearest neighbors, logistic regression, decision trees, and support vector machines).

### Findings
This report documents the initial phase of a machine learning classification project using the bank marketing dataset. The core business objective is to predict whether a client will subscribe to a term deposit, enabling the bank to target marketing efforts more effectively, reduce wasted outreach, and improve campaign conversion rates.

A review of the dataset revealed no true missing values. However, several categorical features contained "unknown" entries that serve as placeholders for missing data and require special treatment during preprocessing. Feature data types were appropriate overall: numeric variables were stored as numeric, and categorical variables were stored as object/string types. Two important modeling considerations were also noted: pdays = 999 is a meaningful sentinel value rather than missing data, and duration should be excluded in realistic predictive settings since it is not known before a call ends.

For the modeling setup, features were limited to client-level bank information variables only:
age, job, marital status, education, default, housing, and loan.
The target variable y was binary-encoded from yes/no to 1/0. During preprocessing, age was imputed and scaled; categorical variables had "unknown" entries replaced with NaN, followed by imputation and one-hot encoding.

Prior to model training, a baseline was established by predicting the majority class (no) for all observations. With 36,548 out of 41,188 records labeled no, this yielded a baseline accuracy of 88.73%, the minimum benchmark any classifier must exceed. This also highlighted a key limitation: accuracy alone is a misleading metric on imbalanced datasets.

A basic Logistic Regression model was trained on the encoded bank information features. It achieved 88.74% accuracy, nearly identical to the baseline, but predicted only the majority class, failing to identify any positive cases. This resulted in 0 precision, 0 recall, and 0 F1-score for the yes class, confirming that high accuracy did not translate to practical usefulness for identifying likely subscribers.

Logistic Regression was then compared against KNN, Decision Tree, and SVM using default settings. Among models that completed within the runtime window, Logistic Regression achieved the highest test accuracy (88.74%), followed by KNN (88.14%) and Decision Tree (87.24%). KNN was the fastest to fit, while the Decision Tree showed clear signs of overfitting, with its training accuracy significantly exceeding its test accuracy. The default SVM failed to complete within the allotted time, a notable finding in itself regarding its computational cost on this dataset.

To address these limitations, F1-score was identified as a more appropriate tuning metric than raw accuracy, given the class imbalance. The next phase will use GridSearchCV to tune hyperparameters across Logistic Regression, KNN, Decision Tree, and SVM, ensuring model comparison is grounded in a meaningful balance of precision and recall.

The key takeaway from this phase is that initial models achieved high accuracy but offered little practical value, over-reliant on the majority class. Moving forward, the focus will shift to hyperparameter tuning and improved evaluation metrics to build models that more effectively identify minority-class subscribers.
