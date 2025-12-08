from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator, BranchPythonOperator
from datetime import datetime, timedelta
import boto3
import pandas as pd
import mlflow
import os

# Configuration - À adapter selon l'environnement EC2
S3_BUCKET = "mlops-dvc-s3store"  # Nom du bucket S3
S3_PREFIX = "last_weeks/"
S3_REGION = "eu-north-1"
MLFLOW_EXPERIMENT_NAME = "rakuten_classification"

# Chemins sur l'EC2 (à adapter selon votre installation)
PROJECT_DIR = os.getenv("AIRFLOW_PROJECT_DIR", "/home/ubuntu/JUIL25-CMLOPS-RAKUTEN")
TRAINING_DIR = os.path.join(PROJECT_DIR, "data/training_temp")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

default_args = {
    'owner': 'fdemi',
    'retries': 2,
    'retry_delay': timedelta(minutes=5)
}


def compare_models():
    """Compare F1-score du nouveau modèle vs ancien"""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    
    # Récupérer dernier run (nouveau modèle)
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    runs = client.search_runs(experiment.experiment_id, order_by=["start_time DESC"], max_results=1)
    # new_f1 = runs[0].data.metrics.get('f1_score_macro', 0)
    new_f1 = runs[0].data.metrics.get('f1_score_weighted', 0)
    
    # Récupérer modèle en production
    try:
        prod_model = client.get_registered_model("production_model")
        prod_version = prod_model.latest_versions[0]
        prod_run = client.get_run(prod_version.run_id)
        # current_f1 = prod_run.data.metrics.get('f1_score_macro', 0)
        current_f1 = prod_run.data.metrics.get('f1_score_weighted', 0)
    except:
        current_f1 = 0  # Pas de modèle en production
    
    print(f"F1 nouveau: {new_f1}, F1 actuel: {current_f1}")
    
    # Décision de promotion (+2% minimum)
    if new_f1 > current_f1 + 0.02:
        return 'version_with_dvc'
    else:
        return 'skip_deployment'

def upload_combined_data():
    """Upload le dataset combiné vers S3 comme nouvel historique (accumulation progressive)"""
    s3 = boto3.client('s3', region_name=S3_REGION)
    
    print("\n" + "="*60)
    print("MISE À JOUR DE L'HISTORIQUE SUR S3")
    print("="*60)
    
    combined_path = os.path.join(TRAINING_DIR, 'combined_data.csv')
    
    # Vérifier que le fichier existe
    if not os.path.exists(combined_path):
        raise FileNotFoundError(f"Fichier combined_data.csv non trouvé: {combined_path}")
    
    # Afficher les statistiques avant upload
    df_combined = pd.read_csv(combined_path)
    print(f"📊 Dataset à uploader:")
    print(f"  - Nombre d'échantillons: {len(df_combined)}")
    print(f"  - Colonnes: {list(df_combined.columns)}")
    
    # Upload vers S3 comme nouveau historical.csv
    s3_key = 'training/historical.csv'
    print(f"\n📤 Upload vers S3: s3://{S3_BUCKET}/{s3_key}")
    
    s3.upload_file(
        combined_path,
        S3_BUCKET,
        s3_key
    )
    
    print(f"✅ Historique mis à jour sur S3")
    print(f"📝 Prochaine exécution utilisera ce fichier (S0 + S1 + ... + Sn + Sn+1)")
    print("="*60)

with DAG(
    'retraining',
    default_args=default_args,
    description='Pipeline de réentraînement',
    schedule_interval=None,  # Déclenché manuellement ou par DAG 1
    start_date=datetime(2025, 1, 1),
    catchup=False
) as dag:
    
    # Étape 1: Entraîner le modèle en mode retrain
    train = BashOperator(
        task_id='train_model',
        bash_command=f'cd {PROJECT_DIR} && docker compose --profile gpu up traingpu',
        env={'PATH': '/usr/local/bin:/usr/bin:/bin', 'TRAIN_MODE': 'retrain'}
    )
    
    # predict = BashOperator(
    #     task_id='predict',
    #     bash_command=f'cd {PROJECT_DIR} && docker compose --profile gpu up inference',
    #     env={'PATH': '/usr/local/bin:/usr/bin:/bin'}
    # )
    
    # Étape 2: Comparer les modèles
    compare = BranchPythonOperator(
        task_id='compare_models',
        python_callable=compare_models
    )
    
    # Étape 3a: Versioning avec DVC (si modèle validé)
    dvc_add = BashOperator(
        task_id='version_with_dvc',
        bash_command=f'cd {PROJECT_DIR} && dvc add models/*.keras models/*.pkl && dvc push'
    )
    
    # Étape 3b: Skip si modèle pas assez bon
    skip = BashOperator(
        task_id='skip_deployment',
        bash_command='echo "Modèle non validé, pas de déploiement"'
    )
    
    # Étape 4: Commit Git
    git_commit = BashOperator(
        task_id='git_commit',
        bash_command=f'''
            cd {PROJECT_DIR} && \
            git add models/*.dvc .dvc/config && \
            git commit -m "chore: update model after retraining" && \
            git push origin main
        '''
    )

    
    # Définir l'ordre des tâches
    train >> compare
    compare >> dvc_add >> git_commit
    compare >> skip