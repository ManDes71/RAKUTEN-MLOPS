#!/usr/bin/env python3
"""
Script de test MLflow à exécuter depuis un conteneur Docker
"""
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
import time

def test_mlflow_from_container():
    """Test MLflow depuis un conteneur Docker"""
    print("🔍 Test de connexion MLflow depuis conteneur...")
    
    # Configuration pour connexion interne Docker
    mlflow.set_tracking_uri("http://mlflow:5000")
    
    try:
        # Test de connexion
        experiments = mlflow.search_experiments()
        print(f"✅ Connexion MLflow réussie ! {len(experiments)} expériences trouvées.")
        
        # Créer une expérience de test
        experiment_name = "docker_test_mlflow"
        try:
            experiment_id = mlflow.create_experiment(experiment_name)
            print(f"✅ Expérience '{experiment_name}' créée avec ID: {experiment_id}")
        except mlflow.exceptions.MlflowException:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            experiment_id = experiment.experiment_id
            print(f"✅ Expérience '{experiment_name}' existe déjà (ID: {experiment_id})")
        
        mlflow.set_experiment(experiment_name)
        
        # Test d'enregistrement d'un run simple
        with mlflow.start_run(run_name="docker_test_run"):
            print("📊 Test d'enregistrement depuis Docker...")
            
            # Créer des données factices
            X, y = make_classification(n_samples=100, n_features=4, random_state=42)
            
            # Entraîner un modèle simple
            model = LogisticRegression(random_state=42)
            model.fit(X, y)
            
            # Logger des paramètres
            mlflow.log_param("model_type", "LogisticRegression")
            mlflow.log_param("test_from", "docker_container")
            mlflow.log_param("n_samples", 100)
            
            # Logger des métriques
            accuracy = model.score(X, y)
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("test_timestamp", time.time())
            
            # Logger le modèle
            mlflow.sklearn.log_model(model, "docker_test_model")
            
            print(f"✅ Test Docker réussi (accuracy: {accuracy:.3f})")
        
        print("\n🎉 Test MLflow depuis Docker complété !")
        print("👉 Vérifiez l'interface MLflow: http://localhost:5000")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur de connexion MLflow: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_mlflow_from_container()
    if success:
        print("\n✅ MLflow est opérationnel pour vos conteneurs Docker !")
    else:
        print("\n❌ Problème de configuration MLflow")