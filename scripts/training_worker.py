#!/usr/bin/env python3
"""
Training Worker - Écoute la queue Redis et lance les entraînements

Ce worker :
- Écoute la queue Redis "training_queue"
- Lance make train-gpu pour chaque job
- Ne modifie PAS train.py (reste compatible avec les appels manuels)
- Tourne sur le HOST (pas dans un container)

Usage:
    python scripts/training_worker.py
    
    # Ou avec le Makefile:
    make worker
"""

import redis
import json
import subprocess
import time
import logging
import sys
from pathlib import Path
from datetime import datetime

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('logs/training_worker.log')
    ]
)
logger = logging.getLogger('training_worker')

# Configuration
REDIS_HOST = "localhost"
REDIS_PORT = 6379
QUEUE_KEY = "training_queue"
POLL_INTERVAL = 5  # secondes entre chaque vérification

# Vérifier qu'on est dans le bon répertoire
PROJECT_ROOT = Path(__file__).parent.parent
if not (PROJECT_ROOT / "Makefile").exists():
    logger.error(f"Makefile non trouvé dans {PROJECT_ROOT}")
    sys.exit(1)


def connect_redis():
    """Connexion à Redis avec retry"""
    max_retries = 5
    retry_delay = 5
    
    for attempt in range(max_retries):
        try:
            client = redis.Redis(
                host=REDIS_HOST,
                port=REDIS_PORT,
                decode_responses=True,
                socket_connect_timeout=5
            )
            client.ping()
            logger.info(f"✓ Connecté à Redis ({REDIS_HOST}:{REDIS_PORT})")
            return client
        except redis.ConnectionError as e:
            if attempt < max_retries - 1:
                logger.warning(f"Tentative {attempt + 1}/{max_retries} échouée: {e}")
                logger.info(f"Nouvelle tentative dans {retry_delay}s...")
                time.sleep(retry_delay)
            else:
                logger.error(f"❌ Impossible de se connecter à Redis après {max_retries} tentatives")
                raise


def check_training_status():
    """Vérifie si un entraînement est déjà en cours"""
    status_file = PROJECT_ROOT / "artifacts" / "training_status.json"
    
    if not status_file.exists():
        return "unknown"
    
    try:
        data = json.loads(status_file.read_text())
        return data.get("status", "unknown")
    except Exception as e:
        logger.error(f"Erreur lecture status: {e}")
        return "unknown"


def run_training(args="all"):
    """
    Lance l'entraînement via make train-gpu
    
    Cette fonction est SIMPLE et ne modifie PAS train.py :
    - Elle appelle juste make train-gpu
    - train.py continue de fonctionner normalement
    - Compatible avec les appels manuels via Makefile
    """
    logger.info(f"🚀 Démarrage de l'entraînement: args={args}")
    
    try:
        # Construire la commande
        cmd = ["make", "train-gpu"]
        
        # Note: Pour passer des arguments à train.py, on pourrait modifier la commande
        # mais pour l'instant on utilise toujours "all" (comportement par défaut)
        # Si besoin, on peut ajouter une variable d'environnement TRAIN_ARGS
        
        logger.info(f"Commande: {' '.join(cmd)}")
        
        # Lancer la commande (bloquant)
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=7200  # Timeout 2h max
        )
        
        if result.returncode == 0:
            logger.info("✅ Entraînement terminé avec succès")
            logger.info(f"Stdout: {result.stdout[-500:]}")  # Dernières 500 chars
            return True
        else:
            logger.error(f"❌ Entraînement échoué (code: {result.returncode})")
            logger.error(f"Stderr: {result.stderr[-500:]}")
            return False
            
    except subprocess.TimeoutExpired:
        logger.error("❌ Timeout: l'entraînement a dépassé 2h")
        return False
    except Exception as e:
        logger.error(f"❌ Erreur lors du lancement: {e}")
        return False


def process_job(job_data):
    """Traite un job d'entraînement"""
    logger.info("=" * 80)
    logger.info(f"📋 Nouveau job: {job_data}")
    logger.info("=" * 80)
    
    args = job_data.get("args", "all")
    timestamp = job_data.get("timestamp", "unknown")
    
    # Vérifier qu'aucun entraînement n'est en cours
    status = check_training_status()
    if status == "running":
        logger.warning("⚠️  Un entraînement est déjà en cours, job remis en queue")
        return False  # Le job sera remis en queue
    
    # Lancer l'entraînement
    success = run_training(args)
    
    if success:
        logger.info(f"🎉 Job terminé avec succès (timestamp: {timestamp})")
    else:
        logger.error(f"💥 Job échoué (timestamp: {timestamp})")
    
    return True  # Job traité (succès ou échec)


def main():
    """Boucle principale du worker"""
    logger.info("=" * 80)
    logger.info("🤖 Training Worker démarré")
    logger.info(f"📁 Répertoire: {PROJECT_ROOT}")
    logger.info(f"🔍 Queue: {QUEUE_KEY}")
    logger.info(f"⏱️  Intervalle: {POLL_INTERVAL}s")
    logger.info("=" * 80)
    
    # Connexion à Redis
    try:
        r = connect_redis()
    except Exception as e:
        logger.error(f"Échec de connexion à Redis: {e}")
        sys.exit(1)
    
    # Boucle principale
    logger.info("👂 Écoute de la queue...")
    
    while True:
        try:
            # Attendre un job (bloquant avec timeout)
            result = r.brpop(QUEUE_KEY, timeout=POLL_INTERVAL)
            
            if result:
                _, job_json = result
                job_data = json.loads(job_json)
                
                # Traiter le job
                processed = process_job(job_data)
                
                # Si le job n'a pas pu être traité (training déjà en cours),
                # le remettre en queue
                if not processed:
                    r.lpush(QUEUE_KEY, job_json)
                    time.sleep(30)  # Attendre 30s avant de réessayer
            else:
                # Pas de job, afficher un heartbeat toutes les 60s
                current_time = datetime.now().strftime("%H:%M:%S")
                logger.debug(f"💓 Heartbeat ({current_time}) - En attente de jobs...")
                
        except KeyboardInterrupt:
            logger.info("\n🛑 Arrêt du worker (Ctrl+C)")
            break
        except redis.ConnectionError as e:
            logger.error(f"❌ Perte de connexion Redis: {e}")
            logger.info("🔄 Reconnexion dans 10s...")
            time.sleep(10)
            try:
                r = connect_redis()
            except Exception:
                logger.error("Impossible de reconnecter, arrêt du worker")
                sys.exit(1)
        except Exception as e:
            logger.exception(f"❌ Erreur inattendue: {e}")
            time.sleep(5)
    
    logger.info("👋 Worker arrêté")


if __name__ == "__main__":
    main()
