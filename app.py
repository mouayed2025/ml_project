from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict_client

MODEL_PATH = "classifier.joblib"

app = FastAPI(
    title="API Churn",
    description="Exposition de la fonction predict() via FastAPI",
)

# Chargement du modèle entraîné depuis le disque (une seule fois, au démarrage)
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    model = None
    print(f"Erreur de chargement du modèle ({MODEL_PATH}) : {e}")


class ClientFeatures(BaseModel):
    CreditScore: float
    Gender: int  # 0 = Female, 1 = Male
    Age: float
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float

    # Exemple de requête affiché automatiquement dans Swagger
    model_config = {
        "json_schema_extra": {
            "example": {
                "CreditScore": 850,
                "Gender": 0,
                "Age": 43,
                "Tenure": 2,
                "Balance": 125510.82,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 79084.10,
            }
        }
    }


@app.post("/predict")
def predict(features: ClientFeatures):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.
    Retourne 0 si le client reste, 1 si le client part.
    """
    if model is None:
        raise HTTPException(
            status_code=500,
            detail=f"Modèle non chargé. Vérifiez le chemin MODEL_PATH ({MODEL_PATH}).",
        )
    try:
        client = [
            features.CreditScore,
            features.Gender,
            features.Age,
            features.Tenure,
            features.Balance,
            features.NumOfProducts,
            features.HasCrCard,
            features.IsActiveMember,
            features.EstimatedSalary,
        ]
        prediction = predict_client(model, client)
        if prediction == 1:
            message = "Le client va QUITTER la banque"
        else:
            message = "Le client va RESTER dans la banque"
        return {"prediction": int(prediction), "message": message}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur lors de la prédiction : {e}")
