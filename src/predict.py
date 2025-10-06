from src.features.build_features import TextPreprocessor
from src.features.build_features import ImagePreprocessor
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import json
from tensorflow import keras
import pandas as pd
import argparse
import pickle


class NumpyEncoder(json.JSONEncoder):
    """Encoder JSON personnalisé pour gérer les types NumPy"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)



class Predict:
    def __init__(
        self,
        tokenizer,
        lstm,
        vgg16,
        best_weights,
        mapper,
        filepath,
        imagepath
    ):
        self.tokenizer = tokenizer
        self.lstm = lstm
        self.vgg16 = vgg16
        self.best_weights = best_weights
        self.mapper = mapper
        self.filepath = filepath
        self.imagepath = imagepath

    def preprocess_image(self, image_path, target_size):
        img = load_img(image_path, target_size=target_size)
        img_array = img_to_array(img)
        
        img_array = preprocess_input(img_array)
        return img_array

    def predict(self):
        print("🔍 Démarrage de la prédiction...")
        print("self.filepath = ",self.filepath)
        X = pd.read_csv(self.filepath)[:10] #
        
        text_preprocessor = TextPreprocessor()
        image_preprocessor = ImagePreprocessor(self.imagepath)
        text_preprocessor.preprocess_text_in_df(X, columns=["description"])
        image_preprocessor.preprocess_images_in_df(X)

        sequences = self.tokenizer.texts_to_sequences(X["description"])
        padded_sequences = pad_sequences(
            sequences, maxlen=10, padding="post", truncating="post"
        )

        target_size = (224, 224, 3)
        images = X["image_path"].apply(lambda x: self.preprocess_image(x, target_size))
        images = tf.convert_to_tensor(images.tolist(), dtype=tf.float32)

        lstm_proba = self.lstm.predict([padded_sequences])
        vgg16_proba = self.vgg16.predict([images])
        concatenate_proba = (
            self.best_weights[0] * lstm_proba + self.best_weights[1] * vgg16_proba
        )
        final_predictions = np.argmax(concatenate_proba, axis=1)

        print(f"🔍 Prédictions finales: {final_predictions}")
        print(f"🔍 Classes disponibles dans le mapper: {list(self.mapper.keys())}")
        print(f"🔍 Nombre de classes dans le mapper: {len(self.mapper)}")
        print(f"🔍 Exemple de mapping: {dict(list(self.mapper.items())[:5])}")

        # Convertir en types Python standards pour la sérialisation JSON
        predictions = {}
        for i in range(len(final_predictions)):
            key = int(i)  # Convertir en int Python
            pred_idx = int(final_predictions[i])  # Convertir en int Python
            value = self.mapper.get(str(pred_idx), f"Classe_inconnue_{pred_idx}")
            print(f"🔍 Index {i}: pred_idx={pred_idx}, mapper_value={value}, type={type(value)}")
            # S'assurer que la valeur est aussi un type Python standard
            if hasattr(value, 'item'):  # Si c'est un type NumPy
                value = value.item()
            predictions[key] = value
        
        return predictions



def main():
    parser = argparse.ArgumentParser(description= "Input data")
    
    parser.add_argument("--dataset_path", default = "data/preprocessed/X_train_update.csv", type=str,help="File path for the input CSV file.")
    parser.add_argument("--images_path", default = "data/preprocessed/image_train", type=str,  help="Base path for the images.")
    args = parser.parse_args()
    
    # Debug: vérifier si le fichier existe
    import os
    print(f"🔍 Working directory: {os.getcwd()}")
    print(f"🔍 Dataset path: {args.dataset_path}")
    print(f"🔍 Absolute path: {os.path.abspath(args.dataset_path)}")
    print(f"🔍 File exists: {os.path.exists(args.dataset_path)}")
    if os.path.exists("data/preprocessed"):
        print(f"🔍 Files in data/preprocessed/:")
        for f in os.listdir("data/preprocessed")[:10]:
            print(f"   - {f}")
    else:
        print("❌ Directory data/preprocessed/ does not exist!")

    # --- Wait for necessary files to exist (makes predict robust when compose starts services concurrently)
    def wait_for_file(path, timeout=300, poll_interval=1):
        """Wait until path exists or timeout (seconds) reached. Returns True if exists."""
        import time
        start = time.time()
        while not os.path.exists(path):
            elapsed = time.time() - start
            if elapsed > timeout:
                print(f"❌ Timeout waiting for {path} after {timeout}s")
                return False
            print(f"⏳ Waiting for {path} (elapsed {int(elapsed)}s)...")
            time.sleep(poll_interval)
        print(f"✅ Found {path}")
        return True

    # Wait for dataset file
    dataset_ok = wait_for_file(args.dataset_path, timeout=300, poll_interval=2)
    if not dataset_ok:
        raise SystemExit(f"Required dataset not available: {args.dataset_path}")

    # Also ensure models directory and essential model files exist before loading
    models_needed = ["models/tokenizer_config.json", "models/best_lstm_model.h5", "models/best_vgg16_model.h5", "models/best_weights.pkl", "models/mapper.pkl"]
    for m in models_needed:
        # if a model file is missing, wait a shorter time (models usually produced by train step)
        ok = wait_for_file(m, timeout=120, poll_interval=2)
        if not ok:
            raise SystemExit(f"Required model file not available: {m}")
    # Charger les configurations et modèles
    with open("models/tokenizer_config.json", "r", encoding="utf-8") as json_file:
        tokenizer_config = json_file.read()
    tokenizer = keras.preprocessing.text.tokenizer_from_json(tokenizer_config)

    lstm = keras.models.load_model("models/best_lstm_model.h5")
    vgg16 = keras.models.load_model("models/best_vgg16_model.h5")

    #with open("models/best_weights.json", "r") as json_file:
    #    best_weights = json.load(json_file)
    with open("models/best_weights.pkl", "rb") as f:
        best_weights = pickle.load(f)

    #with open("models/mapper.json", "r") as json_file:
    #    mapper = json.load(json_file)
    with open("models/mapper.pkl", "rb") as f:
        mapper = pickle.load(f)

    predictor = Predict(
        tokenizer=tokenizer,
        lstm=lstm,
        vgg16=vgg16,
        best_weights=best_weights,
        mapper=mapper,
        filepath= args.dataset_path,
        imagepath = args.images_path,
    )

    # Création de l'instance Predict et exécution de la prédiction
    predictions = predictor.predict()

    # Affichage des prédictions dans la console
    print("Prédictions :")
    for key, value in predictions.items():
        print(f"Index {key} : {value}")

    # Créer le dossier predictions s'il n'existe pas
    import os
    os.makedirs("predictions", exist_ok=True)

    # Sauvegarde des prédictions avec encoder NumPy personnalisé
    with open("predictions/predictions.json", "w", encoding="utf-8") as json_file:
        json.dump(predictions, json_file, indent=2, cls=NumpyEncoder)
    
    print("✅ Prédictions sauvegardées dans predictions/predictions.json")


if __name__ == "__main__":
    main()