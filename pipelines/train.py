import os
import pickle, argparse
import json
from joblib import load
from pathlib import Path
from models.train_model import TextLSTMModel, ImageVGG16Model, concatenate
from tensorflow import keras
import tensorflow as tf
import logging

MODELS_DIR = os.environ.get("MODELS_DIR", "models")
ARTIFACTS_DIR = os.environ.get("ARTIFACTS_DIR", "artifacts")

logger = logging.getLogger(__name__)
logger.info('training models')

# ----------------------------
# GPU Check
# ----------------------------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("✅ GPU(s) détecté(s) :", gpus)
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ Memory growth activée pour éviter OOM")
    except Exception as e:
        print("⚠️ Impossible d'activer memory growth :", e)
else:
    print("⚠️ Aucun GPU détecté, le script utilisera le CPU")

# ----------------------------
# ----------------------------

def load_entries(file_path = ARTIFACTS_DIR):
    print("load entries")
    print(f"🔍 DEBUG - Loading artifacts from: {file_path}")
    print(f"🔍 DEBUG - Current working directory: {os.getcwd()}")
    
    X_train = load(Path(file_path) / "X_train.pkl")
    y_train = load(Path(file_path) / "y_train.pkl")
    X_val = load(Path(file_path) / "X_val.pkl")
    y_val = load(Path(file_path) / "y_val.pkl")
    
    print(f"🔍 DEBUG - X_train shape: {X_train.shape}")
    print(f"🔍 DEBUG - X_train columns: {X_train.columns.tolist() if hasattr(X_train, 'columns') else 'N/A'}")
    
    return X_train, y_train, X_val, y_val

def text_train(X_train, y_train, X_val, y_val):
    print("Training LSTM Model")
    text_lstm_model = TextLSTMModel()
    text_lstm_model.preprocess_and_fit(X_train, y_train, X_val, y_val)
    print("Finished training LSTM")

def image_train(X_train, y_train, X_val, y_val):
    print("Training VGG")
    
    # Debug: vérifier les chemins d'images
    print(f"🔍 DEBUG - Colonnes de X_train: {X_train.columns.tolist()}")
    if 'image_path' in X_train.columns:
        print(f"🔍 DEBUG - Premiers chemins d'images dans X_train:")
        for idx, path in enumerate(X_train['image_path'].head(5)):
            import os
            exists = os.path.exists(path) if isinstance(path, str) else False
            print(f"   [{idx}] {path} - Exists: {exists}")
    
    # Train VGG16 model
    image_vgg16_model = ImageVGG16Model()
    print("Training VGG16 preprocess_and_fit")
    image_vgg16_model.preprocess_and_fit(X_train, y_train, X_val, y_val)
    print("Finished training VGG")

def concatenate_train(file_path = MODELS_DIR, X_train=None, y_train=None):
    with open(os.path.join(file_path, "tokenizer_config.json"), "r", encoding="utf-8") as json_file:
        tokenizer_config = json_file.read()
    tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(tokenizer_config)
    lstm = keras.models.load_model(os.path.join(file_path, "best_lstm_model.h5"))
    vgg16 = keras.models.load_model(os.path.join(file_path, "best_vgg16_model.h5"))

    print("Training the concatenate model")
    model_concatenate = concatenate(tokenizer, lstm, vgg16)
    lstm_proba, vgg16_proba, new_y_train = model_concatenate.predict(X_train, y_train)
    best_weights = model_concatenate.optimize(lstm_proba, vgg16_proba, new_y_train)
    print("Finished training concatenate model")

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

