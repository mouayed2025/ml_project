import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

import mlflow
import mlflow.sklearn

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT = "Churn_Prediction"


def setup_mlflow():
    """Configure MLflow : serveur de suivi + nom de l'expérience."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


from datetime import datetime, timezone
from elasticsearch import Elasticsearch

ES_URL = "http://localhost:9200"
ES_INDEX = "mlflow-metrics"


def send_to_elasticsearch(document):
    """Envoie un document JSON dans l'index Elasticsearch."""
    try:
        es = Elasticsearch(ES_URL)
        es.index(index=ES_INDEX, document=document)
        print("Données envoyées à Elasticsearch")
    except Exception as e:
        print(f"Elasticsearch indisponible : {e}")


def prepare_data(path="Churn_Modelling.csv"):
    """Charger et prétraiter les données."""
    df = pd.read_csv(path)
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])
    df = df.drop(columns=["Surname", "Geography", "RowNumber", "CustomerId"])
    x = df.drop(columns=["Exited"])
    y = df["Exited"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=1
    )
    print("Données préparées :", x_train.shape, x_test.shape)
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train):
    """Entraîner le modèle et l'enregistrer dans MLflow."""
    setup_mlflow()
    params = {"n_estimators": 100, "random_state": 42}

    mlflow.start_run(run_name="RandomForest")
    mlflow.log_param("n_estimators", params["n_estimators"])
    mlflow.log_param("random_state", params["random_state"])

    model = RandomForestClassifier(**params)
    model.fit(x_train, y_train)

    mlflow.sklearn.log_model(
        model,
        name="random_forest_model",
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
    )
    print("Modèle entraîné")
    return model


def evaluate_model(model, x_test, y_test):
    """Évaluer les performances et les enregistrer dans MLflow."""
    setup_mlflow()
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy :", accuracy * 100)
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))

    mlflow.log_metric("accuracy", accuracy)
    run = mlflow.active_run()
    infos = mlflow.get_run(run.info.run_id)
    send_to_elasticsearch({
        "@timestamp": datetime.now(timezone.utc).isoformat(),
        "type": "evaluation",
        "run_id": run.info.run_id,
        "run_name": run.info.run_name,
        "experiment_id": run.info.experiment_id,
        "experiment_name": MLFLOW_EXPERIMENT,
        "status": "FINISHED",
        "metric_accuracy": accuracy,
        "param_n_estimators": infos.data.params.get("n_estimators"),
        "params": infos.data.params,
        "metrics": {"accuracy": accuracy},
    })
    mlflow.end_run()
    return accuracy


def save_model(model, filename="classifier.joblib"):
    """Sauvegarder le modèle."""
    joblib.dump(model, filename)
    mlflow.log_artifact(filename)
    print("Modèle sauvegardé dans", filename)


def load_model(filename="classifier.joblib"):
    """Charger un modèle sauvegardé."""
    model = joblib.load(filename)
    print("Modèle chargé depuis", filename)
    return model


def predict_client(model, client):
    """Prédire si un client reste (0) ou part (1)."""
    colonnes = [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]
    df_client = pd.DataFrame([client], columns=colonnes)
    prediction = model.predict(df_client)[0]
    if prediction == 1:
        print("Résultat : le client va PARTIR")
    else:
        print("Résultat : le client va RESTER")
    send_to_elasticsearch({
        "@timestamp": datetime.now(timezone.utc).isoformat(),
        "type": "prediction",
        "metric_prediction": int(prediction),
    })
    return prediction
