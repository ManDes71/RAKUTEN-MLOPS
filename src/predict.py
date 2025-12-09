from src.features.build_features import TextPreprocessor
from src.features.build_features import ImagePreprocessor
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import json
import pickle
from tensorflow import keras
import pandas as pd
import argparse
from pathlib import Path

class Predict:
    def __init__(
        self,
        tokenizer,
        lstm,
        cnn_model,
        best_weights,
        mapper,
        filepath,
        imagepath
    ):
        self.tokenizer = tokenizer
        self.lstm = lstm
        self.cnn_model = cnn_model
        self.best_weights = best_weights
        self.mapper = mapper
        self.filepath = filepath.as_posix()
        self.imagepath = imagepath.as_posix() #s'adapter au chemin

    def preprocess_image(self, image_path, target_size):
        img = load_img(image_path, target_size=target_size)
        img_array = img_to_array(img)
        
        img_array = preprocess_input(img_array)
        return img_array

    def predict(self):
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
        cnn_proba = self.cnn_model.predict([images])
        concatenate_proba = (
            self.best_weights[0] * lstm_proba + self.best_weights[1] * cnn_proba
        )
        final_predictions = np.argmax(concatenate_proba, axis=1)

        return {
            i: str(self.mapper[final_predictions[i]])
            for i in range(len(final_predictions))
        }

def main():
    parser = argparse.ArgumentParser(description= "Input data")
    
    parser.add_argument(
        "--dataset_path",
        default=Path("/app/data/preprocessed/X_train_update.csv"),
        type=Path,
        help="File path for the input CSV file."
    )
    parser.add_argument(
        "--images_path",
        default=Path("/app/data/preprocessed/image_train"),
        type=Path,
        help="Base path for the images."
    )
    args = parser.parse_args()

    # Charger les configurations et modèles
    tokenizer_file = Path("models/tokenizer_config.json")

    tokenizer_config = tokenizer_file.read_text(encoding="utf-8")
    tokenizer = keras.preprocessing.text.tokenizer_from_json(tokenizer_config)

    lstm = keras.models.load_model("models/best_lstm_model.keras")
    mobilenetv2 = keras.models.load_model("models/best_mobilenetv2_model.keras")

    # best_weights_file = Path("models/best_weights.json")
    # best_weights = json.loads(best_weights_file.read_text(encoding="utf-8"))

    # mapper_file = Path("models/mapper.json")
    # mapper = json.loads(mapper_file.read_text(encoding="utf-8"))

    best_weights_file = Path("models/best_weights.pkl")
    with open(best_weights_file, 'rb') as f:  # 'rb' pour lire en mode binaire
        best_weights = pickle.load(f)

    mapper_file = Path("models/mapper.pkl")
    with open(mapper_file, 'rb') as f:
        mapper = pickle.load(f)

    predictor = Predict(
        tokenizer=tokenizer,
        lstm=lstm,
        cnn_model=mobilenetv2,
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

    # Sauvegarde des prédictions
    prediction_file = Path("/app/data/preprocessed/predictions.json")
    prediction_file.write_text(json.dumps(predictions, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()