# Wine Classification API 🍷

A Machine Learning API that predicts wine classes using a Support Vector Machine (SVM) model. Built with Scikit-learn, FastAPI, and PostgreSQL.

## Technologies

- Python
- Scikit-learn
- SVM (Support Vector Machine)
- FastAPI
- PostgreSQL
- SQLAlchemy
- Pandas
- Joblib

## Machine Learning Model

- Dataset: Scikit-learn Wine Dataset
- Algorithm: Support Vector Machine (SVM)
- Preprocessing: StandardScaler
- Hyperparameter Tuning: GridSearchCV
- Kernel: RBF
- Best Parameters:
  - C = 1
  - gamma = 0.01
  - kernel = rbf

## Project Structure

```text
wine-classification-api/
│
├── main.py
├── database.py
├── models.py
├── schemas.py
├── requirements.txt
├── svm_wine_model.pkl
│
├── ml/
│   ├── train.py
│   └── predict.py
│
└── README.md
```

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/USERNAME/wine-classification-api.git
cd wine-classification-api
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure PostgreSQL

- Install and run PostgreSQL.
- Create a database named `wine_db`.
- Configure your database connection URL in `database.py`.

### 6. Run the API

```bash
uvicorn main:app --reload
```

### 7. Open API documentation

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict` | Predict wine class |
| GET | `/predictions` | Retrieve prediction history |

## Example Prediction Request

```json
{
  "alcohol": 13.2,
  "malic_acid": 1.78,
  "ash": 2.14,
  "alcalinity_of_ash": 11.2,
  "magnesium": 100,
  "total_phenols": 2.65,
  "flavanoids": 2.76,
  "nonflavanoid_phenols": 0.26,
  "proanthocyanins": 1.28,
  "color_intensity": 4.5,
  "hue": 1.05,
  "od280_od315_of_diluted_wines": 3.4,
  "proline": 1050
}
```

## Example Prediction Response

```json
{
  "prediction": 1,
  "wine_type": "class_1",
  "model_name": "SVM",
  "probabilities": {
    "class_0": 0.1394,
    "class_1": 0.8592,
    "class_2": 0.0013
  }
}
```

## Database

Prediction results are stored in PostgreSQL.

Each record contains:
- Prediction ID
- Predicted class
- Wine type
- Probability of each class

## Features

- Wine classification using SVM
- Feature scaling using StandardScaler
- Hyperparameter optimization with GridSearchCV
- Prediction probabilities
- REST API built with FastAPI
- PostgreSQL integration
- Prediction history

## Author

GitHub: https://github.com/USERNAME