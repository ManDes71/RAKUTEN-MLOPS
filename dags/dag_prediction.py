from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from datetime import datetime, timedelta
import boto3
import json
import os

# Configuration - À adapter selon l'environnement EC2
S3_BUCKET = "mlops-dvc-s3store"  # Nom du bucket S3
S3_PREFIX = "last_weeks/"
S3_REGION = "eu-north-1"

# Chemins sur l'EC2 (à adapter selon votre installation)
PROJECT_DIR = os.getenv("AIRFLOW_PROJECT_DIR", "/home/ubuntu/JUIL25-CMLOPS-RAKUTEN")
DATA_DIR = os.path.join(PROJECT_DIR, "data/last-week")
ARTIFACTS_DIR = os.path.join(PROJECT_DIR, "artifacts")
REPORTS_DIR = os.path.join(ARTIFACTS_DIR, "evidently_reports")

default_args = {
    'owner': 'fdemi',
    'retries': 2,
    'retry_delay': timedelta(minutes=5)
}

def download_from_s3():
    """Télécharge uniquement les fichiers CSV nouveaux depuis S3 vers data/last-week/"""
    
    s3 = boto3.client('s3', region_name=S3_REGION)
    os.makedirs(DATA_DIR, exist_ok=True)

    response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=S3_PREFIX)

    for obj in response.get('Contents', []):
        filename = obj['Key'].split('/')[-1]

        if not filename.endswith('.csv'):
            continue
        
        local_path = os.path.join(DATA_DIR, filename)

        if os.path.exists(local_path):
            print(f"⏭️ Déjà présent, ignoré : {filename}")
            continue
        
        s3.download_file(S3_BUCKET, obj['Key'], local_path)
        print(f"📥 Téléchargé : {filename}")


def check_drift():
    """Lit le dernier rapport de drift et décide si on déclenche le réentraînement"""
    from pathlib import Path
    
    # Trouver le dernier rapport généré
    reports_dir = Path(REPORTS_DIR)
    
    if not reports_dir.exists():
        print("⚠️ Aucun rapport de drift trouvé")
        return 'end'
    
    # Récupérer le dossier le plus récent (timestamp)
    report_dirs = sorted([d for d in reports_dir.iterdir() if d.is_dir()], reverse=True)
    
    if not report_dirs:
        print("⚠️ Aucun dossier de rapport trouvé")
        return 'end'
    
    latest_report_dir = report_dirs[0]
    summary_file = latest_report_dir / 'summary.json'
    
    if not summary_file.exists():
        print(f"⚠️ Fichier summary.json non trouvé dans {latest_report_dir}")
        return 'end'
    
    # Lire le fichier summary.json généré par Evidently
    with open(summary_file, 'r') as f:
        summary = json.load(f)
    
    # Vérifier le drift (target_drift ou data_drift)
    target_drift_detected = summary.get('target_drift', {}).get('drift_detected', False)
    dataset_drift_detected = summary.get('data_drift', {}).get('dataset_drift', False)
    status = summary.get('status', 'unknown')
    
    drift_detected = target_drift_detected or dataset_drift_detected or (status == 'alert')
    
    print(f"📊 Rapport analysé: {latest_report_dir.name}")
    print(f"   Target drift: {target_drift_detected}")
    print(f"   Dataset drift: {dataset_drift_detected}")
    print(f"   Status: {status}")
    print(f"🔍 Drift détecté: {drift_detected}")
    
    return 'trigger_retraining' if drift_detected else 'end'

with DAG(
    'prediction_weekly',
    default_args=default_args,
    description='Pipeline de prédiction hebdomadaire',
    schedule_interval='0 8 * * 1',  # Tous les lundis à 8h
    start_date=datetime(2025, 1, 1),
    catchup=False
) as dag:
    
    # Étape 1: Télécharger depuis S3
    download = PythonOperator(
        task_id='download_from_s3',
        python_callable=download_from_s3
    )
    
    # Étape 2: Prédictions
    predict = BashOperator(
        task_id='predict',
        bash_command=f'cd {PROJECT_DIR} && make inference',
        env={'PATH': '/usr/local/bin:/usr/bin:/bin'}
    )
    
    # Étape 3: Détection de drift avec Evidently
    drift_detection = BashOperator(
        task_id='detect_drift',
        bash_command=f'cd {PROJECT_DIR} && make drift-report'
    )
    
    # Étape 4: Vérifier le drift
    check = PythonOperator(
        task_id='check_drift',
        python_callable=check_drift
    )
    
    # Étape 5: Déclencher le réentraînement si drift
    trigger_retraining = TriggerDagRunOperator(
        task_id='trigger_retraining',
        trigger_dag_id='retraining'
    )
    
    # Tâche de fin
    end = BashOperator(
        task_id='end',
        bash_command='echo "Pas de drift détecté, fin du pipeline"'
    )
    
    # Définir l'ordre des tâches
    download >> predict >> drift_detection >> check
    check >> [trigger_retraining, end]