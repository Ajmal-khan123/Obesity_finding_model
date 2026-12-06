# Obesity Category Prediction

![Python](https://shields.io)
![Scikit-Learn](https://shields.io)
![Pandas](https://shields.io)

A machine learning project that predicts an individual's obesity category based on demographic and physical health metrics using Python and Scikit-Learn.

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset](#-dataset)
- [Tech Stack](#-tech-stack)
- [Workflow](#-workflow)
- [Getting Started](#-getting-started)
- [Usage & Decoding Predictions](#-usage--decoding-predictions)
- [Future Improvements](#-future-improvements)

---

## 📖 Project Overview

This repository contains a Jupyter Notebook (`Obesity_finding_aJkedV.ipynb`) that analyzes health and demographic data to classify individuals into four weight categories:

| Class Index | Obesity Category |
| :---: | :--- |
| `0` | Normal weight |
| `1` | Obese |
| `2` | Overweight |
| `3` | Underweight |

---

## 📊 Dataset

The dataset (`obesity_data.csv`) contains **1,000 records** and **7 columns** with zero missing values:

* **Features (`X`):**
  * `Age`: Age of the individual
  * `Gender`: Categorical (`Male` / `Female`, one-hot encoded)
  * `Height`: Height measurement
  * `Weight`: Weight measurement
  * `BMI`: Body Mass Index
  * `PhysicalActivityLevel`: Numerical activity level indicator
* **Target (`y`):**
  * `ObesityCategory`: One-hot encoded into 4 target columns (`Normal weight`, `Obese`, `Overweight`, `Underweight`)

---

## 🧰 Tech Stack

* **Python 3**
* **Data Manipulation:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`

---

## ⚙️ Workflow

1. **Exploratory Data Analysis (EDA):** Checked dataset dimensions, data types, statistical summaries, and confirmed there are no null values.
2. **Preprocessing:** Applied one-hot encoding (`pd.get_dummies`) to `Gender` and `ObesityCategory`.
3. **Train-Test Split:** Divided the data into **80% training** and **20% testing** sets (`random_state=42`).
4. **Model Training:** Fitted a `LinearRegression` model (`model_1`) on the training set and generated predictions on `X_test`. *(Also includes setup for `KNeighborsRegressor`).*

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python installed along with the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Installation & Execution
1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd obesity-category-prediction
   ```
2. **Ensure the dataset is in the root directory:**
   Place `obesity_data.csv` in the same folder as the notebook.
3. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook Obesity_finding_aJkedV.ipynb
   ```
4. Run all cells from top to bottom.

---

## 📌 Usage & Decoding Predictions

Because `LinearRegression` outputs continuous scores across the 4 one-hot encoded columns, use `np.argmax()` to extract the predicted category:

```python
import numpy as np

# Raw model output
prediction = model_1.predict(X_test)

# Map highest score index back to category name
categories = ["Normal weight", "Obese", "Overweight", "Underweight"]
predicted_indices = np.argmax(prediction, axis=1)
predicted_labels = [categories[i] for i in predicted_indices]

print(predicted_labels[:5])
```

---

## 🔮 Future Improvements

* **Use Classification Algorithms:** Replace `LinearRegression` with dedicated classifiers (`LogisticRegression`, `RandomForestClassifier`, or `GradientBoostingClassifier`) to output true class probabilities.
* **Model Evaluation:** Add accuracy score, precision, recall, F1-score, and a confusion matrix heatmap.
* **Feature Scaling:** Apply `StandardScaler` to numerical features (`Age`, `Height`, `Weight`, `BMI`) before training distance-based models like KNN.
