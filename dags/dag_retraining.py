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
    """Télécharge les nouvelles données depuis S3"""
    s3 = boto3.client('s3', region_name=S3_REGION)
    os.makedirs(os.path.join(TRAINING_DIR, 'last-week'), exist_ok=True)
    os.makedirs(os.path.join(TRAINING_DIR, 'simulated_weeks'), exist_ok=True)
    
    # Télécharger TOUS les fichiers de last-week
    print("📥 Téléchargement des fichiers de last-week...")
    response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix='last-week/')
    files_downloaded = 0
    for obj in response.get('Contents', []):
        key = obj['Key']
        filename = key.split('/')[-1]
        
        # Ignorer le dossier lui-même
        if filename:
            local_path = os.path.join(TRAINING_DIR, 'last-week', filename)
            s3.download_file(S3_BUCKET, key, local_path)
            print(f"  ✅ {filename}")
            files_downloaded += 1
    
    print(f"📊 {files_downloaded} fichiers téléchargés depuis last-week/")
    
    # Télécharger used_indices.json de simulated_weeks
    print("📥 Téléchargement de used_indices.json...")
    s3.download_file(
        S3_BUCKET,
        'simulated_weeks/used_indices.json',
        os.path.join(TRAINING_DIR, 'simulated_weeks', 'used_indices.json')
    )
    print("  ✅ used_indices.json")
    
    # Télécharger historical.csv depuis S3 s'il existe (accumulation progressive)
    print("\n📥 Vérification de historical.csv sur S3...")
    historical_s3_key = 'training/historical.csv'
    historical_local_path = os.path.join(TRAINING_DIR, 'historical_from_s3.csv')
    
    try:
        s3.head_object(Bucket=S3_BUCKET, Key=historical_s3_key)
        # Le fichier existe, le télécharger
        s3.download_file(S3_BUCKET, historical_s3_key, historical_local_path)
        print(f"  ✅ historical.csv téléchargé depuis S3")
        print(f"  📊 Ce fichier contient l'historique accumulé (S0 + S1 + ... + Sn)")
        
        # Créer un flag pour indiquer que historical existe sur S3
        with open(os.path.join(TRAINING_DIR, 'historical_exists.flag'), 'w') as f:
            f.write('true')
    except:
        print(f"  ℹ️  historical.csv n'existe pas encore sur S3")
        print(f"  📝 Première exécution : reconstruction depuis used_indices.json")
        
        # Créer un flag pour indiquer que historical n'existe pas sur S3
        with open(os.path.join(TRAINING_DIR, 'historical_exists.flag'), 'w') as f:
            f.write('false')
    
    print("\n✅ Téléchargement terminé")

def reconstruct_historical():
    """Reconstruit ou charge les données historiques"""
    import sys
    sys.path.insert(0, PROJECT_DIR)
    
    # Vérifier si historical.csv existe sur S3
    flag_path = os.path.join(TRAINING_DIR, 'historical_exists.flag')
    with open(flag_path, 'r') as f:
        historical_exists = f.read().strip() == 'true'
    
    if historical_exists:
        # Utiliser le fichier téléchargé depuis S3
        print("📂 Utilisation de historical.csv depuis S3 (accumulation progressive)")
        historical_from_s3 = os.path.join(TRAINING_DIR, 'historical_from_s3.csv')
        historical_output = os.path.join(TRAINING_DIR, 'historical.csv')
        
        # Copier le fichier
        import shutil
        shutil.copy(historical_from_s3, historical_output)
        
        # Afficher les statistiques
        df = pd.read_csv(historical_output)
        print(f"  ✅ {len(df)} échantillons chargés depuis S3")
        print(f"  📊 Cet historique contient : S0 + S1 + ... + Sn")
        
    else:
        # Première exécution : reconstruire depuis used_indices.json
        print("🔄 Première exécution : reconstruction depuis used_indices.json")
        
        from src.features.used_feature import HistoricalDataReconstructor
        
        reconstructor = HistoricalDataReconstructor(
            data_dir=os.path.join(PROJECT_DIR, "data/preprocessed"),
            indices_file=os.path.join(TRAINING_DIR, 'simulated_weeks', 'used_indices.json')
        )
        
        # Reconstruire et sauvegarder dans TRAINING_DIR
        historical_df = reconstructor.reconstruct_historical_data(
            output_path=os.path.join(TRAINING_DIR, 'historical.csv')
        )
        
        print(f"  ✅ Données historiques reconstruites: {len(historical_df)} échantillons")
        print(f"  📊 Base initiale : S0")
    
    print("✅ Données historiques prêtes")

def concat_data():
    """Concatène les données historiques avec les nouvelles données de la semaine"""
    print("\n" + "="*60)
    print("CONCATÉNATION DES DONNÉES")
    print("="*60)
    
    # Charger les données historiques reconstruites
    print("📥 Chargement des données historiques...")
    historical_path = os.path.join(TRAINING_DIR, 'historical.csv')
    df_historical = pd.read_csv(historical_path)
    print(f"  ✅ {len(df_historical)} échantillons historiques")
    
    # Charger les nouvelles données de la semaine
    print("📥 Chargement des nouvelles données de la semaine...")
    last_week_dir = os.path.join(TRAINING_DIR, 'last-week')
    
    # Charger X_week.csv
    x_week_path = os.path.join(last_week_dir, 'X_week.csv')
    if not os.path.exists(x_week_path):
        raise FileNotFoundError(f"Fichier X_week.csv non trouvé: {x_week_path}")
    df_x_week = pd.read_csv(x_week_path)
    
    # Charger Y_week.csv
    y_week_path = os.path.join(last_week_dir, 'Y_week.csv')
    if not os.path.exists(y_week_path):
        raise FileNotFoundError(f"Fichier Y_week.csv non trouvé: {y_week_path}")
    df_y_week = pd.read_csv(y_week_path)
    
    # Vérifier que X et Y ont le même nombre de lignes
    if len(df_x_week) != len(df_y_week):
        raise ValueError(f"Incohérence: X_week ({len(df_x_week)}) != Y_week ({len(df_y_week)})")
    
    # Combiner X et Y de la semaine
    df_new_week = pd.concat([df_x_week, df_y_week], axis=1)
    print(f"  ✅ {len(df_new_week)} nouveaux échantillons de la semaine")
    
    # Concaténer historique + nouvelle semaine
    print("🔗 Concaténation des données...")
    df_combined = pd.concat([df_historical, df_new_week], ignore_index=True)
    
    # Sauvegarder le dataset combiné
    combined_path = os.path.join(TRAINING_DIR, 'combined_data.csv')
    df_combined.to_csv(combined_path, index=False)
    
    print(f"\n📊 Résumé:")
    print(f"  - Données historiques: {len(df_historical)} échantillons")
    print(f"  - Nouvelles données: {len(df_new_week)} échantillons")
    print(f"  - Total combiné: {len(df_combined)} échantillons")
    print(f"  - Fichier sauvegardé: {combined_path}")
    
    print("\n" + "="*60)
    print("✅ CONCATÉNATION TERMINÉE")
    print("="*60)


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
    
    # Étape 1: Télécharger les données
    download = PythonOperator(
        task_id='download_data',
        python_callable=download_data
    )
    
    # Étape 1.5: Reconstruire les données historiques
    reconstruct = PythonOperator(
        task_id='reconstruct_historical',
        python_callable=reconstruct_historical
    )
    
    # Étape 2: Concaténer les données
    concat = PythonOperator(
        task_id='concat_data',
        python_callable=concat_data
    )
    
    # Étape 3: Entraîner le modèle en mode retrain
    train = BashOperator(
        task_id='train_model',
        bash_command=f'cd {PROJECT_DIR} && TRAIN_MODE=retrain make train-gpu',
        env={
            'PATH': '/usr/local/bin:/usr/bin:/bin',
            'TRAIN_MODE': 'retrain'  # Mode retrain pour split_train_test
        }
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
    download >> reconstruct >> concat >> train >> compare
    compare >> dvc_add >> git_commit >> update_historical
    compare >> skip