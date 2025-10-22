import pickle
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path

def check_mapper():
    """Affiche le contenu de mapper.pkl et vérifie le nombre de classes."""
    mapper_file = Path("models/mapper.pkl")
    with open(mapper_file, 'rb') as f:
        mapper = pickle.load(f)
    print("=== Contenu de mapper.pkl ===")
    print(mapper)
    print(f"Nombre de classes mappées : {len(mapper)}")
    print(f"Clés disponibles : {sorted(mapper.keys())}")
    return mapper

def check_target_classes():
    """Affiche les classes uniques dans Y_train_CVw08PX.csv."""
    target = pd.read_csv("data/preprocessed/Y_train_CVw08PX.csv")
    unique_classes = target["prdtypecode"].unique()
    print("\n=== Classes uniques dans Y_train_CVw08PX.csv ===")
    print(unique_classes)
    print(f"Nombre de classes uniques : {len(unique_classes)}")
    return unique_classes

def check_model_outputs(lstm, vgg16, concatenate):
    """Forme de sortie des modèles"""
    print("\n=== Sortie des modèles ===")
    print(f"Sortie du modèle LSTM : {lstm.output_shape}")
    print(f"Sortie du modèle VGG16 : {vgg16.output_shape}")
    print(f"Sortie du modèle concatenate : {concatenate.output_shape}")

def check_predictions(predictor, X_sample):
    """Teste les prédictions sur un échantillon de données."""
    predictions = predictor.predict(X_sample)
    print("\n=== Prédictions brutes ===")
    print(predictions)
    return predictions

def main():
    # 1. Vérifier le mapper
    mapper = check_mapper()

    # 2. Vérifier les classes dans Y_train_CVw08PX.csv
    unique_classes = check_target_classes()

    # 3. Charger les modèles
    lstm = keras.models.load_model("models/best_lstm_model.h5")
    vgg16 = keras.models.load_model("models/best_vgg16_model.h5")
    concatenate = keras.models.load_model("models/concatenate.h5")

    # 4. Vérifier la sortie des modèles
    check_model_outputs(lstm, vgg16,concatenate)

    # 5. Tester les prédictions (optionnel, si vous avez un échantillon de données)
    # Exemple : charger un échantillon de X_train_update.csv
    X_sample = pd.read_csv("data/preprocessed/X_train_update.csv").head(5)
    # Ici, vous devrez adapter pour utiliser votre classe Predict
    # predictor = Predict(...)
    # predictions = check_predictions(predictor, X_sample)

if __name__ == "__main__":
    main()