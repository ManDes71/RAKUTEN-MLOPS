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

def download_data():
    """Télécharge les nouvelles données et l'historique depuis S3"""
    s3 = boto3.client('s3', region_name=S3_REGION)
    os.makedirs(os.path.join(TRAINING_DIR, 'new'), exist_ok=True)
    os.makedirs(os.path.join(TRAINING_DIR, 'historical'), exist_ok=True)
    
    # Télécharger nouvelles données preprocessées
    response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=S3_PREFIX)
    for obj in response.get('Contents', []):
        filename = obj['Key'].split('/')[-1]
        if filename.endswith('.csv') and 'historical' not in obj['Key']:
            s3.download_file(S3_BUCKET, obj['Key'], os.path.join(TRAINING_DIR, 'new', filename))
    
    # Télécharger données historiques
    s3.download_file(
        S3_BUCKET,
        'preprocessed/historical/training_data.csv',
        os.path.join(TRAINING_DIR, 'historical', 'training_data.csv')
    )
    print("Données téléchargées")

def concat_data():
    """Concatène les nouvelles données avec l'historique"""
    # Charger historique
    df_historical = pd.read_csv(os.path.join(TRAINING_DIR, 'historical', 'training_data.csv'))
    
    # Charger nouvelles données
    new_dir = os.path.join(TRAINING_DIR, 'new')
    new_files = [os.path.join(new_dir, f) for f in os.listdir(new_dir) if f.endswith('.csv')]
    df_new = pd.concat([pd.read_csv(f) for f in new_files], ignore_index=True)
    
    # Concaténer
    df_combined = pd.concat([df_historical, df_new], ignore_index=True)
    df_combined.to_csv(os.path.join(TRAINING_DIR, 'combined_data.csv'), index=False)
    
    print(f"Données concaténées: {len(df_combined)} lignes")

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
    """Upload le dataset combiné vers S3 comme nouvel historique"""
    s3 = boto3.client('s3', region_name=S3_REGION)
    s3.upload_file(
        os.path.join(TRAINING_DIR, 'combined_data.csv'),
        S3_BUCKET,
        'preprocessed/historical/training_data.csv'
    )
    print("Historique mis à jour sur S3")

with DAG(
    'retraining',
    default_args=default_args,
    description='Pipeline de réentraînement',
    schedule_interval=None,  # Déclenché manuellement ou par DAG 1
    start_date=datetime(2025, 1, 1),
    catchup=False
) as dag:
    
    # Étape 1: Télécharger les données
    download = PythonOperator(
        task_id='download_data',
        python_callable=download_data
    )
    
    # Étape 2: Concaténer les données
    concat = PythonOperator(
        task_id='concat_data',
        python_callable=concat_data
    )
    
    # Étape 3: Entraîner le modèle
    train = BashOperator(
        task_id='train_model',
        bash_command=f'cd {PROJECT_DIR} && make train-gpu',
        env={'PATH': '/usr/local/bin:/usr/bin:/bin'}
    )
    
    # Étape 4: Comparer les modèles
    compare = BranchPythonOperator(
        task_id='compare_models',
        python_callable=compare_models
    )
    
    # Étape 5a: Versioning avec DVC (si modèle validé)
    dvc_add = BashOperator(
        task_id='version_with_dvc',
        bash_command=f'cd {PROJECT_DIR} && dvc add models/*.keras models/*.pkl && dvc push'
    )
    
    # Étape 5b: Skip si modèle pas assez bon
    skip = BashOperator(
        task_id='skip_deployment',
        bash_command='echo "Modèle non validé, pas de déploiement"'
    )
    
    # Étape 6: Commit Git
    git_commit = BashOperator(
        task_id='git_commit',
        bash_command=f'''
            cd {PROJECT_DIR} && \
            git add models/*.dvc .dvc/config && \
            git commit -m "chore: update model after retraining" && \
            git push origin main
        '''
    )
    
    # Étape 7: Mettre à jour l'historique sur S3
    update_historical = PythonOperator(
        task_id='update_historical',
        python_callable=upload_combined_data
    )
    
    # Définir l'ordre des tâches
    download >> concat >> train >> compare
    compare >> dvc_add >> git_commit >> update_historical
    compare >> skip