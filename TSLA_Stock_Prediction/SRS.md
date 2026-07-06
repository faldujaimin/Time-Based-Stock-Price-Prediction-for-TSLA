# Software Requirements Specification (SRS)
## For TSLA Stock Prediction Project



### 1. Introduction
#### 1.1 Purpose
The purpose of this document is to define the requirements, specifications, and architecture for the **TSLA Stock Prediction** machine learning pipeline and web application. This document serves as a guide for developers, reviewers, and stakeholders.

#### 1.2 Scope
The software system is an end-to-end Machine Learning pipeline designed to predict the next day's closing stock price based on historical data. The project includes:
- Automated data fetching and preprocessing.
- Feature engineering (technical indicators).
- Training and evaluation of multiple regression models (Linear Regression, Decision Tree, Random Forest).
- A Flask-based web application that allows users to upload custom CSV datasets for real-time predictions.

#### 1.3 Definitions, Acronyms, and Abbreviations
- **ML**: Machine Learning
- **EDA**: Exploratory Data Analysis
- **RSI**: Relative Strength Index
- **MA**: Moving Average
- **EMA**: Exponential Moving Average
- **CSV**: Comma-Separated Values

---

### 2. Overall Description
#### 2.1 Product Perspective
The system operates as a standalone Python-based web application and ML pipeline. It consists of a backend data processing module, an ML training engine, and a frontend web interface.

#### 2.2 Product Functions
- **Data Collection**: Fetch historical stock data via `yfinance` or accept user-uploaded CSV files.
- **Preprocessing & Feature Engineering**: Calculate lag features, moving averages (10-day, 50-day), EMA, and RSI. Handle missing values robustly for datasets of varying sizes.
- **Model Training**: Train historical data on Linear Regression, Decision Tree Regressor, and Random Forest Regressor models.
- **Evaluation**: Output metrics (MAE, MSE, RMSE, R²) and save visualizations (trends, correlation heatmaps, feature importance).
- **Inference/Prediction**: Accept real-time CSV uploads via the web app to predict the next step's closing price.

#### 2.3 User Characteristics
- **End Users**: Traders, students, or analysts who want to upload a CSV file and get a quick prediction for the next day's close.
- **Developers/Data Scientists**: Technical users who will interact with the Jupyter Notebooks for EDA or modify the source code in `src/` to tune hyperparameters.

#### 2.4 Operating Environment
- **OS**: Windows, macOS, or Linux.
- **Frameworks**: Python 3.8+, Flask, Pandas, Scikit-Learn, YFinance.

---

### 3. System Features
#### 3.1 Data Pipeline & Preprocessing
- **Description**: The system must ingest CSV data, strip whitespace from headers, map alternative column names (e.g., "Shares Traded" to "Volume"), format dates, sort chronologically, and generate technical indicators.
- **Inputs**: Raw CSV file or `yfinance` dataframe.
- **Outputs**: Processed dataframe with no `NaN` values, featuring `MA_10`, `MA_50`, `EMA_10`, and `RSI`.

#### 3.2 Machine Learning Engine
- **Description**: The system must train three distinct algorithms on 80% of the time-series data and test on 20%.
- **Action**: Outputs `.pkl` model files for persistence.
- **Constraint**: Models must not use shuffled data during train/test splits to maintain time-series integrity.

#### 3.3 Web Application (Flask)
- **Description**: A user-friendly web interface.
- **Action**: Accepts `.csv` file uploads, dynamically cleans the data, allows the user to select their desired ML model via a dropdown menu, and outputs the predicted closing price.
- **Error Handling**: Must gracefully handle datasets smaller than 50 rows or files with non-standard date formats.

---

### 4. Non-Functional Requirements
#### 4.1 Performance Requirements
- Model inference (predicting the next close) must execute in under 2 seconds upon CSV upload.
- The system must be capable of processing at least 10 years of daily stock data without memory overflow.

#### 4.2 Reliability & Robustness
- The web application must not crash if a user uploads a small dataset (e.g., 1 week of data). It must use backfilling and sensible default parameters (e.g., RSI = 50) to fulfill moving average requirements.
- The backend must handle commas in numeric CSV strings and gracefully coerce them to valid floats.

#### 4.3 Maintainability
- The codebase follows a strict modular structure (`src/`, `notebooks/`, `app/`, `outputs/`, `models/`) to ensure easy debugging and future scalability.

---

### 5. External Interface Requirements
#### 5.1 User Interfaces
- **Web Interface**: Minimalist HTML/CSS interface containing a file upload form, a dropdown menu for model selection, and a submission button.

#### 5.2 Software Interfaces
- **Scikit-Learn API**: Used for model initialization, training, and metrics calculation.
- **Pandas API**: Used for all dataframe manipulation and CSV parsing.
- **Flask API**: Handles HTTP GET/POST requests and routing.
