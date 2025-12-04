import os
import pickle, argparse
import json
import time
import requests
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from joblib import load
from pathlib import Path
from models.train_model import TextLSTMModel, ImageMobileNetV2Model, concatenate
from tensorflow import keras
import tensorflow as tf
import logging
from monitoring.metrics import TrainingMetrics
# Ajout MLflow et subprocess pour les tags
#import mlflow
#import subprocess

MODELS_DIR = os.environ.get("MODELS_DIR", "models")
ARTIFACTS_DIR = os.environ.get("ARTIFACTS_DIR", "artifacts")
API_WEBHOOK_URL = os.environ.get("API_WEBHOOK_URL", "http://api:8000/webhooks/training-complete")

# Configuration Email
SMTP_SENDER = os.environ.get("SMTP_SENDER")
NOTIFICATION_EMAILS = os.environ.get("NOTIFICATION_EMAIL", "")  # Support multiple emails
SMTP_SERVER = os.environ.get("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD")

logger = logging.getLogger(__name__)
logger.info('training models')

# Initialiser le système de métriques
metrics = TrainingMetrics(job_name='ml_training')

# ==================== NOTIFICATION FUNCTIONS ====================

def write_training_status(status, metrics_data=None, error=None):
    """Écrit le statut d'entraînement dans un fichier JSON"""
    status_file = Path(ARTIFACTS_DIR) / "training_status.json"
    
    data = {
        "status": status,  # "running", "completed", "failed"
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics_data or {},
        "error": error
    }
    
    try:
        status_file.write_text(json.dumps(data, indent=2))
        logger.info(f"✅ Training status written: {status}")
    except Exception as e:
        logger.error(f"Failed to write training status: {e}")

def send_email_notification(status, metrics_data):
    """Envoie une notification par email (supporte plusieurs destinataires)"""
    if not SMTP_SENDER or not NOTIFICATION_EMAILS or not SMTP_PASSWORD:
        logger.debug("Email not configured, skipping notification")
        return
    
    # Parse multiple emails (séparés par virgule ou point-virgule)
    email_list = [email.strip() for email in NOTIFICATION_EMAILS.replace(';', ',').split(',') if email.strip()]
    
    if not email_list:
        logger.warning("No valid email addresses found in NOTIFICATION_EMAIL")
        return
    
    # Emoji selon le statut
    emoji = "🎉" if status == "completed" else "❌" if status == "failed" else "🚀"
    subject = f"{emoji} Rakuten ML - Entraînement {status}"
    
    # Construction du corps HTML
    metrics_html = ""
    if metrics_data:
        metrics_html = "<h3>Métriques d'entraînement :</h3><ul>"
        if "lstm_accuracy" in metrics_data:
            metrics_html += f"<li><strong>LSTM Accuracy:</strong> {metrics_data['lstm_accuracy']:.2%}</li>"
        if "mobilenetv2_accuracy" in metrics_data:
            metrics_html += f"<li><strong>MobileNetV2 Accuracy:</strong> {metrics_data['mobilenetv2_accuracy']:.2%}</li>"
        if "total_duration" in metrics_data:
            duration_min = metrics_data['total_duration'] / 60
            metrics_html += f"<li><strong>Durée totale:</strong> {duration_min:.1f} minutes ({metrics_data['total_duration']:.1f}s)</li>"
        if "step" in metrics_data:
            metrics_html += f"<li><strong>Étape:</strong> {metrics_data['step']}</li>"
        metrics_html += "</ul>"
    
    error_html = ""
    if status == "failed" and "error" in (metrics_data or {}):
        error_html = f"<h3 style='color: red;'>Erreur :</h3><pre>{metrics_data['error']}</pre>"
    
    body = f"""
    <html>
      <head></head>
      <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
        <div style="max-width: 600px; margin: 0 auto; padding: 20px; border: 1px solid #ddd; border-radius: 10px;">
          <h2 style="color: {'#28a745' if status == 'completed' else '#dc3545' if status == 'failed' else '#007bff'};">
            {emoji} Entraînement ML {status.upper()}
          </h2>
          
          {metrics_html}
          {error_html}
          
          <hr style="margin: 20px 0; border: none; border-top: 1px solid #ddd;">
          
          <p style="color: #666; font-size: 0.9em;">
            <strong>Timestamp:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br>
            <strong>Projet:</strong> Rakuten Classification ML<br>
          </p>
          
          <p style="margin-top: 20px;">
            <a href="http://localhost:3000" style="display: inline-block; padding: 10px 20px; background-color: #007bff; color: white; text-decoration: none; border-radius: 5px;">
              📊 Voir le Dashboard Grafana
            </a>
          </p>
        </div>
      </body>
    </html>
    """
    
    try:
        msg = MIMEMultipart('alternative')
        msg['From'] = SMTP_SENDER
        msg['To'] = ', '.join(email_list)  # Join multiple emails
        msg['Subject'] = subject
        
        msg.attach(MIMEText(body, 'html'))
        
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls()
            server.login(SMTP_SENDER, SMTP_PASSWORD)
            server.send_message(msg)
        
        logger.info(f"✅ Email notification sent to {len(email_list)} recipient(s): {', '.join(email_list)}")
    except Exception as e:
        logger.error(f"Failed to send email notification: {e}")



def notify_api_webhook(status, metrics_data):
    """Envoie une notification au webhook de l'API"""
    try:
        payload = {
            "status": status,
            "timestamp": datetime.now().isoformat(),
            "metrics": metrics_data
        }
        response = requests.post(API_WEBHOOK_URL, json=payload, timeout=5)
        if response.status_code == 200:
            logger.info("✅ API webhook notification sent")
        else:
            logger.warning(f"API webhook failed: {response.status_code}")
    except Exception as e:
        logger.warning(f"Failed to send API webhook (API may not be running): {e}")

def notify_training_complete(status, metrics_data=None, error=None):
    """Notification multi-canal de fin d'entraînement"""
    logger.info(f"📢 Sending notifications: status={status}")
    
    # 1. Fichier de statut (toujours)
    write_training_status(status, metrics_data, error)
    
    # 2. Email (si configuré)
    if status in ["completed", "failed"]:
        send_email_notification(status, metrics_data or {})
    
    # 3. Webhook API (si disponible)
    if status in ["completed", "failed"]:
        notify_api_webhook(status, metrics_data or {})

# ==================== END NOTIFICATION FUNCTIONS ====================

def load_entries(file_path = ARTIFACTS_DIR):
    print("load entries")
    X_train = load(Path(file_path) / "X_train.pkl")
    y_train = load(Path(file_path) / "y_train.pkl")
    X_val = load(Path(file_path) / "X_val.pkl")
    y_val = load(Path(file_path) / "y_val.pkl")
    return X_train, y_train, X_val, y_val

def text_train(X_train, y_train, X_val, y_val, epochs=5, batch_size=32):
    print("Training LSTM Model")
    # Enregistrer le début de l'entraînement
    metrics.record_training_start('lstm', len(X_train), len(X_val))
    metrics.push_metrics()  # ← PUSH immédiatement pour que Grafana voit "EN COURS"
    start_time = time.time()
    text_lstm_model = TextLSTMModel()
    try:
        history = text_lstm_model.preprocess_and_fit(
            X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size
        )
        duration = time.time() - start_time
        # Enregistrer et pusher les métriques
        metrics.record_training_metrics('lstm', history, duration)
        metrics.push_metrics()
        print(f"Finished training LSTM (duration: {duration:.2f}s)")
    except Exception as e:
        logger.error(f"LSTM training failed: {e}")
        metrics.record_training_failure('lstm', 'training')
        metrics.push_metrics()
        raise

def image_train(X_train, y_train, X_val, y_val, epochs=2, batch_size=32):
    print("Training MobileNetV2")
    # Enregistrer le début de l'entraînement
    metrics.record_training_start('mobilenetv2', len(X_train), len(X_val))
    metrics.push_metrics()  # ← PUSH immédiatement pour que Grafana voit "EN COURS"
    start_time = time.time()
    image_mobilenet_model = ImageMobileNetV2Model()
    try:
        history = image_mobilenet_model.preprocess_and_fit(
            X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size
        )
        duration = time.time() - start_time
        # Enregistrer et pusher les métriques
        metrics.record_training_metrics('mobilenetv2', history, duration)
        metrics.push_metrics()
        print(f"Finished training MobileNetV2 (duration: {duration:.2f}s)")
    except Exception as e:
        logger.error(f"MobileNetV2 training failed: {e}")
        metrics.record_training_failure('mobilenetv2', 'training')
        metrics.push_metrics()
        raise

def concatenate_train(file_path = MODELS_DIR, X_train=None, y_train=None, X_val=None, y_val=None):
    print("Training the concatenate model")
    start_time = time.time()
    
    try:
        # Marquer le début de l'entraînement concatenate
        metrics.training_in_progress.labels(model_type='concatenate').set(1)
        metrics.push_metrics()
        
        with open(os.path.join(file_path, "tokenizer_config.json"), "r", encoding="utf-8") as json_file:
            tokenizer_config = json_file.read()
        tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(tokenizer_config)
        lstm = keras.models.load_model(os.path.join(file_path, "best_lstm_model.keras"))
        mobilenet = keras.models.load_model(os.path.join(file_path, "best_mobilenetv2_model.keras"))

        model_concatenate = concatenate(tokenizer, lstm, mobilenet)
        lstm_proba, mobilenet_proba, new_y_train = model_concatenate.predict(X_train, y_train)
        best_weights = model_concatenate.optimize(lstm_proba, mobilenet_proba, new_y_train, X_val, y_val)
        
        # Calculer l'accuracy sur les données de validation si disponibles
        val_accuracy = None
        if X_val is not None and y_val is not None:
            lstm_proba_val, mobilenet_proba_val, new_y_val = model_concatenate.predict(X_val, y_val)
            # Prédiction finale avec les poids optimisés
            concatenate_proba_val = best_weights[0] * lstm_proba_val + best_weights[1] * mobilenet_proba_val
            # Convertir les probabilités en prédictions de classe
            concatenate_predictions = concatenate_proba_val.argmax(axis=1)
            # Calculer l'accuracy
            val_accuracy = (concatenate_predictions == new_y_val).mean()
            print(f"Concatenate model validation accuracy: {val_accuracy:.4f}")
        
        duration = time.time() - start_time
        
        # Enregistrer les métriques
        metrics.training_duration.labels(model_type='concatenate', stage='optimization').set(duration)
        metrics.training_success.labels(model_type='concatenate', stage='optimization').set(1)
        metrics.last_training_timestamp.labels(model_type='concatenate').set(time.time())
        
        # Enregistrer l'accuracy si disponible
        if val_accuracy is not None:
            metrics.validation_accuracy.labels(model_type='concatenate').set(val_accuracy)
            print(f"Enregistrement concatenate  accuracy: {val_accuracy:.4f}")
        
        # Marquer la fin de l'entraînement concatenate
        metrics.training_in_progress.labels(model_type='concatenate').set(0)
        metrics.push_metrics()
        
        print(f"Finished training concatenate model (duration: {duration:.2f}s)")
    except Exception as e:
        logger.error(f"Concatenate training failed: {e}")
        metrics.training_in_progress.labels(model_type='concatenate').set(0)
        metrics.record_training_failure('concatenate', 'optimization')
        metrics.push_metrics()
        raise

    with open(os.path.join(file_path, "best_weights.pkl"), "wb") as file:
        pickle.dump(best_weights, file)

    num_classes = 27

    proba_lstm = keras.layers.Input(shape=(num_classes,))
    proba_vgg16 = keras.layers.Input(shape=(num_classes,))

    weighted_proba = keras.layers.Lambda(
        lambda x: best_weights[0] * x[0] + best_weights[1] * x[1]
    )([proba_lstm, proba_vgg16])

    concatenate_model = keras.models.Model(
        inputs=[proba_lstm, proba_vgg16], outputs=weighted_proba
    )

    # Enregistrer le modèle au format h5
    concatenate_model.save(os.path.join(file_path, "concatenate.keras"))


def main():
    overall_start_time = time.time()
    training_metrics = {}

    

    # Initialiser toutes les métriques training_in_progress à 0 pour qu'elles soient visibles dans Grafana
    metrics.training_in_progress.labels(model_type='lstm').set(0)
    metrics.training_in_progress.labels(model_type='mobilenetv2').set(0)
    metrics.training_in_progress.labels(model_type='concatenate').set(0)
    metrics.push_metrics()

    # Notification de démarrage
    notify_training_complete("running", {"message": "Training started"})

   
    try:
        # Étape 1 : Chargement des données (0-10%)
        metrics.update_progress(stage=1, progress_percent=0)
        metrics.push_metrics()
        
        X_train, y_train, X_val, y_val = load_entries()
        
        metrics.update_progress(stage=1, progress_percent=10)
        metrics.push_metrics()

        parser = argparse.ArgumentParser(description="Training pipeline")
        parser.add_argument("step", nargs="?", default="all",
                            choices=["all","allButImage","text","image","concatenate"],
                            help="Etape à exécuter")
        parser.add_argument("--image-epochs", type=int, default=2, help="Nombre d'epochs pour MobileNetV2")
        parser.add_argument("--image-batch-size", type=int, default=32, help="Batch size pour MobileNetV2")
        parser.add_argument("--lstm-epochs", type=int, default=5, help="Nombre d'epochs pour LSTM")
        parser.add_argument("--lstm-batch-size", type=int, default=32, help="Batch size pour LSTM")
        args = parser.parse_args()

        if args.step in ("all","allButImage","text"):
            # Étape 2 : LSTM (10-40%)
            metrics.update_progress(stage=2, progress_percent=10)
            metrics.push_metrics()
            
            text_train(X_train, y_train, X_val, y_val, epochs=args.lstm_epochs, batch_size=args.lstm_batch_size)
            # Récupérer les métriques LSTM depuis le système de monitoring
            training_metrics["lstm_accuracy"] = metrics.get_validation_accuracy("lstm")
            
            metrics.update_progress(stage=2, progress_percent=40)
            metrics.push_metrics()
            
        if args.step in ("all","image"):
            # Étape 3 : MobileNetV2 (40-70%)
            metrics.update_progress(stage=3, progress_percent=40)
            metrics.push_metrics()
            
            image_train(X_train, y_train, X_val, y_val, epochs=args.image_epochs, batch_size=args.image_batch_size)
            # Récupérer les métriques MobileNetV2 depuis le système de monitoring
            training_metrics["mobilenetv2_accuracy"] = metrics.get_validation_accuracy("mobilenetv2")
            
            metrics.update_progress(stage=3, progress_percent=70)
            metrics.push_metrics()
            
        if args.step in ("all","allButImage","concatenate"):
            # Étape 4 : Concatenate (70-95%)
            metrics.update_progress(stage=4, progress_percent=70)
            metrics.push_metrics()
            
            concatenate_train(MODELS_DIR, X_train, y_train, X_val, y_val)
            # Récupérer les métriques concatenate depuis le système de monitoring
            print(f"metrics.get_validation_accuracy('concatenate'): {metrics.get_validation_accuracy('concatenate'):.4f}")
            training_metrics["concatenate_accuracy"] = metrics.get_validation_accuracy("concatenate")
            
            metrics.update_progress(stage=4, progress_percent=95)
            metrics.push_metrics()
        
        # Calcul de la durée totale
        total_duration = time.time() - overall_start_time
        training_metrics["total_duration"] = total_duration
        training_metrics["step"] = args.step
        
        # Étape 5 : Terminé (100%)
        metrics.update_progress(stage=5, progress_percent=100)
        metrics.push_metrics()
        
        # Notification de succès
        logger.info(f"🎉 Training completed successfully in {total_duration:.1f}s")
        notify_training_complete("completed", training_metrics)
        
    except Exception as e:
        # Réinitialiser la progression en cas d'erreur
        metrics.update_progress(stage=0, progress_percent=0)
        metrics.push_metrics()
        
        # Notification d'échec
        logger.error(f"❌ Training failed: {e}")
        notify_training_complete("failed", error=str(e))
        raise

    
if __name__ == "__main__":
    log_fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    
    main()

