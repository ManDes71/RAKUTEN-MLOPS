#!/usr/bin/env python3
"""
Script de test pour vérifier la connexion MLflow
"""
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
import time

def test_mlflow_connection():
    """Test basique de connexion MLflow"""
    print("🔍 Test de connexion MLflow...")
    
    # Configuration
    mlflow.set_tracking_uri("http://localhost:5000")
    
    try:
        # Test de connexion
        experiments = mlflow.search_experiments()
        print(f"✅ Connexion MLflow réussie ! {len(experiments)} expériences trouvées.")
        
        # Créer une expérience de test
        experiment_name = "test_mlflow_connection"
        try:
            experiment_id = mlflow.create_experiment(experiment_name)
            print(f"✅ Expérience '{experiment_name}' créée avec ID: {experiment_id}")
        except mlflow.exceptions.MlflowException:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            experiment_id = experiment.experiment_id
            print(f"✅ Expérience '{experiment_name}' existe déjà (ID: {experiment_id})")
        
        mlflow.set_experiment(experiment_name)
        
        # Test d'enregistrement d'un run simple
        with mlflow.start_run(run_name="test_run"):
            print("📊 Test d'enregistrement de métriques...")
            
            # Créer des données factices
            X, y = make_classification(n_samples=100, n_features=4, random_state=42)
            
            # Entraîner un modèle simple
            model = LogisticRegression(random_state=42)
            model.fit(X, y)
            
            # Logger des paramètres
            mlflow.log_param("model_type", "LogisticRegression")
            mlflow.log_param("n_samples", 100)
            mlflow.log_param("n_features", 4)
            
            # Logger des métriques
            accuracy = model.score(X, y)
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("timestamp", time.time())
            
            # Logger le modèle
            mlflow.sklearn.log_model(model, "test_model")
            
            print(f"✅ Métriques enregistrées (accuracy: {accuracy:.3f})")
            print("✅ Modèle enregistré")
        
        print("\n🎉 Test MLflow complété avec succès !")
        print("👉 Vérifiez l'interface MLflow: http://localhost:5000")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur de connexion MLflow: {e}")
        return False

if __name__ == "__main__":
    success = test_mlflow_connection()
    if success:
        print("\n✅ MLflow est prêt pour vos expériences de Deep Learning !")
    else:
        print("\n❌ Veuillez vérifier la configuration MLflow")