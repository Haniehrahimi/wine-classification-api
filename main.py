from fastapi import FastAPI,HTTPException
import joblib
import pandas as pd

from schemas import WineInput,PredictionResponse

from database import engine,Base
import models

from sqlalchemy.orm import Session
from fastapi import Depends
from database import SessionLocal

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

Base.metadata.create_all(bind=engine)

app = FastAPI()

model = joblib.load("svm_wine_model.pkl")

@app.post("/predict", response_model=PredictionResponse)
def predict_wine(wine: WineInput,db:Session = Depends(get_db)):

    try:
        data = pd.DataFrame([{
            "alcohol": wine.alcohol,
            "malic_acid": wine.malic_acid,
            "ash": wine.ash,
            "alcalinity_of_ash": wine.alcalinity_of_ash,
            "magnesium": wine.magnesium,
            "total_phenols": wine.total_phenols,
            "flavanoids": wine.flavanoids,
            "nonflavanoid_phenols": wine.nonflavanoid_phenols,
            "proanthocyanins": wine.proanthocyanins,
            "color_intensity": wine.color_intensity,
            "hue": wine.hue,
            "od280/od315_of_diluted_wines": wine.od280_od315_of_diluted_wines,
            "proline": wine.proline
        }])

        prediction = int(model.predict(data)[0])

        probabilities = model.predict_proba(data)[0]

        wine_classes = {
            0: "class_0",
            1: "class_1",
            2: "class_2"
        }

        wine_probabilities = {
            "class_0": float(probabilities[0]),
            "class_1": float(probabilities[1]),
            "class_2": float(probabilities[2])
        }
          
        db_prediction = models.Prediction(
        prediction=prediction,
        wine_type=wine_classes[prediction],
        class_0_probability=wine_probabilities["class_0"],
        class_1_probability=wine_probabilities["class_1"],
        class_2_probability=wine_probabilities["class_2"]
    )

        db.add(db_prediction)
        db.commit()
        db.refresh(db_prediction)

        return PredictionResponse(
            prediction=prediction,
            wine_type=wine_classes[prediction],
            model_name="SVM",
            probabilities=wine_probabilities
        )
      

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
        
        

@app.get("/")
def home():
    return {
        "message":"Welcome to wine classification API",
        "model":"SVM",
        "version":"1.0.0",
        "docs":"/docs"
    }
    
@app.get("/about")
def about():
     return {
        "project": "Wine Classification",
        "algorithm": "Support Vector Machine",
        "kernel": "RBF",
        "dataset": "Wine Dataset",
        "features": 13,
        "classes": 3,
        "test_accuracy": 1.0
    }
     
@app.get("/predictions")
def get_predictions(db:Session = Depends(get_db)):
    return db.query(models.Prediction).all()
