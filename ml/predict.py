import joblib

model = joblib.load("svm_wine_model.pkl")

def predict_wine(data):
    prediction = model.predict(data)[0]
    probabilities = model.predict_proba(data)[0]
    return int(prediction),probabilities