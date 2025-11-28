from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from datetime import datetime, timedelta
import boto3
import json
import os

# TODO: Configurer ces variables
S3_BUCKET = "mlops-dvc-s3store"  # Nom du bucket S3
S3_PREFIX = "last_weeks/"
EVIDENTLY_IMAGE = "evidently-drift:latest"  # Image Docker

default_args = {
    'owner': 'fdemi',
    'retries': 2,
    'retry_delay': timedelta(minutes=5)
}

def download_from_s3():
    """Télécharge uniquement les fichiers CSV nouveaux depuis S3 vers /tmp/raw/"""
    
    s3 = boto3.client('s3', region_name="eu-north-1")
    local_dir = '/tmp/raw'
    os.makedirs(local_dir, exist_ok=True)

    response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=S3_PREFIX)

    for obj in response.get('Contents', []):
        filename = obj['Key'].split('/')[-1]

        if not filename.endswith('.csv'):
            continue
        
        local_path = os.path.join(local_dir, filename)

        # Vérifie si le fichier est déjà présent localement
        if os.path.exists(local_path):
            print(f"⏭️ Déjà présent, ignoré : {filename}")
            continue
        
        # Téléchargement si non existant
        s3.download_file(S3_BUCKET, obj['Key'], local_path)
        print(f"📥 Téléchargé : {filename}")


def check_drift():
    """Lit le rapport de drift et décide si on déclenche le réentraînement"""
    with open('/tmp/drift_output/drift_report.json', 'r') as f:     # TODO: Ajuster le chemin
        report = json.load(f)
    
    drift_detected = report.get('drift_detected', False)
    print(f"Drift détecté: {drift_detected}")
    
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
    
    # Étape 2: Preprocessing
    preprocess = BashOperator(
        task_id='preprocess',
        bash_command='cd /home/fdemi/Projet_MLOPS/JUIL25-CMLOPS-RAKUTEN && make preprocess'  # TODO: Ajuster le chemin si nécessaire
    )
    
    
    # Étape 3: Prédictions
    predict = BashOperator(
        task_id='predict',
        bash_command='cd /home/fdemi/Projet_MLOPS/JUIL25-CMLOPS-RAKUTEN && make predict'  # TODO: Ajuster le chemin si nécessaire
    )
    
    # Étape 4: Détection de drift avec Evidently
    drift_detection = DockerOperator(
        task_id='detect_drift',
        image=EVIDENTLY_IMAGE,
        api_version='auto',
        auto_remove=True,
        docker_url='unix://var/run/docker.sock',
        mounts=[
            {'source': '/tmp/predictions', 'target': '/data/predictions', 'type': 'bind'},
            {'source': '/tmp/reference', 'target': '/data/reference', 'type': 'bind'},
            {'source': '/tmp/drift_output', 'target': '/data/output', 'type': 'bind'}
        ]
    )
    
    # Étape 5: Vérifier le drift
    check = PythonOperator(
        task_id='check_drift',
        python_callable=check_drift
    )
    
    # Étape 6: Déclencher le réentraînement si drift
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
    download >> preprocess >> predict >> drift_detection >> check
    check >> [trigger_retraining, end]