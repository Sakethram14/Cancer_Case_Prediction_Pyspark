<div align="center">

# 🔬 Cancer Case Prediction

### A Streamlit application for multi-class cancer-type classification using a Random Forest model

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/Dataset-Synthetic-6C5CE7" alt="Synthetic dataset" />
</p>

**An interactive machine-learning demonstration that classifies records into six cancer-related categories from demographic, lifestyle, medical-history, and symptom features.**

</div>

---

## 📌 Project Overview

Cancer Case Prediction is a machine-learning demonstration built around a **Random Forest classifier** and a **Streamlit interface**. It uses a synthetic patient dataset containing demographic information, lifestyle factors, medical history, and symptom indicators to classify records into one of six target categories.

The application is designed to make the prediction workflow accessible through an interactive interface. Users can enter patient-related values, request a prediction, view the model's class-probability outputs, and explore visual summaries of the dataset.

> **Important:** This project uses synthetic data and is intended only for educational and demonstration purposes. It is not a medical diagnostic tool and must not be used to make healthcare decisions.

## ✨ Key Features

- **🧠 Random Forest classification** — trains a `RandomForestClassifier` with 100 estimators and a fixed random state.
- **🔄 Automated preprocessing** — applies `StandardScaler` to numerical features and `OneHotEncoder` to categorical features.
- **🖥️ Interactive Streamlit interface** — provides sidebar controls for entering patient-related information.
- **📊 Class-probability display** — shows the predicted class alongside the probability values returned by the model.
- **📈 Dataset exploration** — includes an age-distribution histogram and a smoking-status comparison across cancer categories.
- **⚡ Streamlit caching** — caches the trained model and loaded dataset to avoid repeating these operations on every app interaction.

## 🧩 Application Workflow

```mermaid
flowchart TD
    A["Synthetic Cancer Dataset<br/>CSV"] --> B["Load with Pandas"]
    B --> C["Separate Features and Target"]
    C --> D["Preprocessing Pipeline"]
    D --> E["StandardScaler<br/>OneHotEncoder"]
    E --> F["Random Forest Classifier"]
    G["Streamlit Sidebar Inputs"] --> H["Build Prediction Record"]
    F --> I["Trained Model"]
    H --> J["Model Prediction"]
    I --> J
    J --> K["Predicted Cancer Category"]
    J --> L["Class Probability Values"]
    B --> M["Dataset Visualizations"]
```

## 🗂️ Dataset

The repository includes `synthetic_cancer_dataset.csv`, which is loaded directly by the Streamlit application.

| Dataset property | Details |
|---|---:|
| Records | 2,400 |
| Total columns | 20 |
| Input features | 19 |
| Target column | `Cancer_Type` |
| Target categories | 6 |
| Records per category | 400 |

### Target Categories

| Cancer type | Records |
|---|---:|
| Lung Cancer | 400 |
| Cervical Cancer | 400 |
| Oral Cancer | 400 |
| Breast Cancer | 400 |
| Leukemia | 400 |
| No Cancer | 400 |

### Feature Groups

The dataset contains the following input columns:

| Feature group | Columns |
|---|---|
| Demographic and body measurements | `Age`, `Gender`, `BMI` |
| Lifestyle | `Smoking`, `Alcohol` |
| Medical history | `Family_History` |
| Symptoms and indicators | `Fatigue`, `Weight_Loss`, `Fever`, `Night_Sweats`, `Loss_of_Appetite`, `Cough`, `Shortness_of_Breath`, `Chest_Pain`, `Abnormal_Bleeding`, `Mouth_Pain`, `Ulcers`, `Lump_in_Breast`, `Easy_Bruising` |

The target variable is `Cancer_Type`.

## ⚙️ Machine-Learning Pipeline

The model pipeline is constructed in `streamlit_app.py` using scikit-learn.

1. **Load the dataset** — read `synthetic_cancer_dataset.csv` with Pandas.
2. **Separate features and target** — use all columns except `Cancer_Type` as model inputs.
3. **Identify feature types** — detect numerical and categorical columns from their data types.
4. **Preprocess the data**:
   - `StandardScaler` standardizes numerical columns.
   - `OneHotEncoder(handle_unknown='ignore')` encodes categorical columns and handles categories not seen during fitting.
5. **Train the classifier** — fit a `RandomForestClassifier(n_estimators=100, random_state=42)` after preprocessing.
6. **Generate predictions** — use `predict()` for the predicted category and `predict_proba()` for the model's class-probability outputs.

The trained pipeline is cached with Streamlit's `st.cache_resource`, while the dataset is cached with `st.cache_data`.

## 🖥️ Application Interface

The current application contains three main interaction areas:

- **Patient Information sidebar** — input controls for age, gender, smoking status, genetic risk, physical activity, alcohol intake, and BMI.
- **Prediction Result** — displays the predicted cancer category and a probability table for the model classes.
- **Dataset Visualizations** — provides:
  - Distribution of patient age.
  - Smoking status across cancer types.

## 🏗️ Repository Structure

```text
Cancer_Case_Prediction_Pyspark/
│
├── streamlit_app.py
│   └── Streamlit interface, preprocessing pipeline, model training,
│       prediction display, and dataset visualizations
│
├── synthetic_cancer_dataset.csv
│   └── Synthetic dataset used to train the classifier and populate the app
│
├── requirements.txt
│   └── Python dependencies
│
├── LICENSE
│   └── Repository license
│
└── README.md
    └── Project documentation
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Sakethram14/Cancer_Case_Prediction_Pyspark.git
cd Cancer_Case_Prediction_Pyspark
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the Streamlit application

```bash
streamlit run streamlit_app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser to access the application.

## 📦 Dependencies

The project's `requirements.txt` lists the following packages:

| Package | Purpose |
|---|---|
| `streamlit` | Interactive web application |
| `pandas` | Dataset loading and manipulation |
| `scikit-learn` | Preprocessing and Random Forest classification |
| `seaborn` | Statistical visualizations |
| `matplotlib` | Plot rendering |

## ⚠️ Implementation Notes and Limitations

A few details are important when interpreting the current repository:

- **Synthetic data:** the CSV is explicitly a synthetic dataset. Results from this application do not establish clinical validity or real-world cancer-prediction performance.
- **No reported evaluation metrics:** the current app fits the pipeline on the complete CSV and does not implement a train/test split or report held-out accuracy, precision, recall, F1-score, or a confusion matrix. Therefore, no model-performance claim should be inferred from the displayed predictions.
- **Probability interpretation:** the values displayed from `predict_proba()` are model probability estimates. They have not been shown to be calibrated confidence scores.
- **Input/data-schema mismatch:** the current sidebar code requests a `Genetic_Risk` column, while the CSV contains `Family_History`. The form also includes `Physical_Activity`, which is not a dataset feature. The `Genetic_Risk` lookup can raise a `KeyError` before the prediction interface is usable; the form and training schema should be aligned.
- **Fixed values in the prediction template:** the app starts from the first dataset row and updates only selected fields. Other feature values remain taken from that first row rather than being entered independently by the user.
- **PySpark is not currently used:** despite the repository name, the checked-in application uses Pandas and scikit-learn. The current source does not contain a PySpark data-processing or model-training pipeline.

These notes describe the checked-in implementation and should be revisited if the application code is updated.

## 🔮 Potential Improvements

- Align the Streamlit input fields with the actual dataset schema.
- Allow users to enter all relevant model features instead of inheriting unedited values from the first CSV row.
- Add a stratified train/test split and cross-validation.
- Report classification metrics and a confusion matrix on held-out data.
- Evaluate probability calibration before presenting outputs as confidence.
- Add input validation and automated tests for the preprocessing and prediction flow.
- If PySpark is an intended project requirement, implement and document a genuine Spark-based data-processing or model-training workflow.

## 🛡️ Responsible Use

This application is an academic/demo machine-learning project built with synthetic data. It is **not validated for clinical use**, does not diagnose cancer, and should not be used to guide screening, treatment, or other medical decisions. Any real-world medical application would require appropriate clinical data, rigorous validation, expert oversight, and applicable regulatory review.

## 📄 License

Refer to the repository's `LICENSE` file for the applicable terms.

---

<div align="center">

**Built as a machine-learning and data-visualization project.**

</div>
