import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split,GridSearchCV

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import joblib

wine = load_wine()

X = pd.DataFrame(wine.data,columns=wine.feature_names)
y = wine.target

# print("Database:",X.shape)

# print("\nFirst 5 rows:")
# print(X.head())

# print("\nFeature names:")
# print(X.columns)

# print("\n Target classes: ")
# print(wine.target_names)

# print("\n Class distribution: ")
# print(pd.Series(y).value_counts())

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

# print("\n Train shape: ",X_train.shape)
# print("\n Test shape: ",X_test.shape)

pipeline = Pipeline([
    ("scaler",StandardScaler()),
    ("svm",SVC(probability=True,kernel="rbf",C=1,gamma="scale"))
])

pipeline.fit(X_train,y_train)

y_pred = pipeline.predict(X_test)

print("Accuracy: ",accuracy_score(y_test,y_pred))

print("\n Classification Report: ")
print(classification_report(y_test,y_pred))

print("\n Confusion Matrix: ")
print(confusion_matrix(y_test,y_pred))

param_grid = [
    {
        "svm__kernel":["linear"],
        "svm__C":[0.1,1,10,100]
    },
    {
        "svm__kernel":["rbf"],
        "svm__C":[0.1,1,10,100],
        "svm__gamma":["scale","auto",0.01,0.1,1]
    },
    {
        "svm__kernel":["poly"],
        "svm__C":[0.1,1,10],
        "svm__gamma":["scale","auto"],
        "svm__degree":[2,3]
    }
]

grid_search = GridSearchCV(estimator=pipeline,param_grid=param_grid,cv=5,scoring="accuracy",n_jobs=-1,verbose=1)

grid_search.fit(X_train,y_train)

print("Best Parameters: ")
print(grid_search.best_params_)

print("\n Best CV Accuracy: ")
print(grid_search.best_score_)

best_model = grid_search.best_estimator_

y_pred_best = best_model.predict(X_test)

print("\n Test Accuracy: ")
print(accuracy_score(y_test,y_pred_best))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_best))

joblib.dump(best_model,"svm_wine_model.pkl")
print("Model saved successfully!")
