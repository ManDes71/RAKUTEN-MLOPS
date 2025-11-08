import os
import pickle, argparse
import json
import time
from joblib import load
from pathlib import Path
from models.train_model import TextLSTMModel, ImageMobileNetV2Model, concatenate
from tensorflow import keras
import tensorflow as tf
import logging
from monitoring.metrics import TrainingMetrics

MODELS_DIR = os.environ.get("MODELS_DIR", "models")
ARTIFACTS_DIR = os.environ.get("ARTIFACTS_DIR", "artifacts")

logger = logging.getLogger(__name__)
logger.info('training models')

# Initialiser le système de métriques
metrics = TrainingMetrics(job_name='ml_training')

def load_entries(file_path = ARTIFACTS_DIR):
    print("load entries")
    X_train = load(Path(file_path) / "X_train.pkl")
    y_train = load(Path(file_path) / "y_train.pkl")
    X_val = load(Path(file_path) / "X_val.pkl")
    y_val = load(Path(file_path) / "y_val.pkl")
    return X_train, y_train, X_val, y_val

def text_train(X_train, y_train, X_val, y_val):
    print("Training LSTM Model")
    
    # Enregistrer le début de l'entraînement
    metrics.record_training_start('lstm', len(X_train), len(X_val))
    
    start_time = time.time()
    text_lstm_model = TextLSTMModel()
    
    try:
        history = text_lstm_model.preprocess_and_fit(X_train, y_train, X_val, y_val)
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

def image_train(X_train, y_train, X_val, y_val):
    print("Training MobileNetV2")
    
    # Enregistrer le début de l'entraînement
    metrics.record_training_start('mobilenetv2', len(X_train), len(X_val))
    
    start_time = time.time()
    image_mobilenet_model = ImageMobileNetV2Model()
    
    try:
        history = image_mobilenet_model.preprocess_and_fit(X_train, y_train, X_val, y_val)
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

def concatenate_train(file_path = MODELS_DIR, X_train=None, y_train=None):
    print("Training the concatenate model")
    start_time = time.time()
    
    try:
        with open(os.path.join(file_path, "tokenizer_config.json"), "r", encoding="utf-8") as json_file:
            tokenizer_config = json_file.read()
        tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(tokenizer_config)
        lstm = keras.models.load_model(os.path.join(file_path, "best_lstm_model.h5"))
        mobilenet = keras.models.load_model(os.path.join(file_path, "best_mobilenetv2_model.h5"))

        model_concatenate = concatenate(tokenizer, lstm, mobilenet)
        lstm_proba, mobilenet_proba, new_y_train = model_concatenate.predict(X_train, y_train)
        best_weights = model_concatenate.optimize(lstm_proba, mobilenet_proba, new_y_train)
        
        duration = time.time() - start_time
        
        # Enregistrer le succès (pas d'historique Keras pour ce modèle)
        metrics.training_duration.labels(model_type='concatenate', stage='optimization').set(duration)
        metrics.training_success.labels(model_type='concatenate', stage='optimization').set(1)
        metrics.last_training_timestamp.labels(model_type='concatenate').set(time.time())
        metrics.push_metrics()
        
        print(f"Finished training concatenate model (duration: {duration:.2f}s)")
    except Exception as e:
        logger.error(f"Concatenate training failed: {e}")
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
    concatenate_model.save(os.path.join(file_path, "concatenate.h5"))


def main():
    X_train, y_train, X_val, y_val = load_entries()

    parser = argparse.ArgumentParser(description="Training pipeline")
    parser.add_argument("step", nargs="?", default="all",
                        choices=["all","allButImage","text","image","concatenate"],
                        help="Etape à exécuter")
    args = parser.parse_args()

    if args.step in ("all","allButImage","text"):
        text_train(X_train, y_train, X_val, y_val)
    if args.step in ("all","image"):
        image_train(X_train, y_train, X_val, y_val)
    if args.step in ("all","allButImage","concatenate"):
        concatenate_train(MODELS_DIR, X_train, y_train)

    
if __name__ == "__main__":
    log_fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    
    main()

