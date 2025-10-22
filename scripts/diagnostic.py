import os
import pickle
import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Constantes
EXPECTED_PREPROCESSED_FILES = [
    "X_train_update.csv",
    "X_test_update.csv",
    "Y_train_CVw08PX.csv"
]
EXPECTED_MODELS = [
    "best_lstm_model.h5",
    "best_vgg16_model.h5",
    "concatenate.h5"
]
EXPECTED_PICKLE_FILES = [
    "mapper.pkl",
    "best_weights.pkl"
]
DEFAULT_MODEL_PATH = Path("models")
DEFAULT_DATA_PATH = Path("data/preprocessed")


def verify_file_exists_and_not_empty(file_path: Path) -> None:
    """
    Vérifie qu'un fichier existe et n'est pas vide.
    
    Args:
        file_path: Chemin du fichier à vérifier
        
    Raises:
        FileNotFoundError: Si le fichier n'existe pas
        ValueError: Si le fichier est vide
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Fichier manquant : {file_path}")
    if file_path.stat().st_size == 0:
        raise ValueError(f"Fichier vide : {file_path}")


def check_mapper(mapper_path: Path = DEFAULT_MODEL_PATH / "mapper.pkl") -> Dict[Any, Any]:
    """
    Affiche le contenu de mapper.pkl et vérifie le nombre de classes.
    
    Args:
        mapper_path: Chemin vers le fichier mapper.pkl
        
    Returns:
        Dictionnaire contenant le mapping des classes
        
    Raises:
        FileNotFoundError: Si le fichier mapper n'existe pas
    """
    verify_file_exists_and_not_empty(mapper_path)
    
    with mapper_path.open('rb') as f:
        mapper = pickle.load(f)
    
    logger.info("=== Contenu de mapper.pkl ===")
    logger.info(f"Mapper: {mapper}")
    logger.info(f"Nombre de classes mappées : {len(mapper)}")
    logger.info(f"Clés disponibles : {sorted(mapper.keys())}")
    
    return mapper


def check_best_weights(weights_path: Path = DEFAULT_MODEL_PATH / "best_weights.pkl") -> Dict[str, Any]:
    """
    Affiche le contenu de best_weights.pkl et vérifie les informations stockées.
    
    Args:
        weights_path: Chemin vers le fichier best_weights.pkl
        
    Returns:
        Dictionnaire contenant les informations des poids
        
    Raises:
        FileNotFoundError: Si le fichier best_weights n'existe pas
    """
    verify_file_exists_and_not_empty(weights_path)
    
    with weights_path.open('rb') as f:
        weights_info = pickle.load(f)
    
    logger.info("\n=== Contenu de best_weights.pkl ===")
    
    if isinstance(weights_info, dict):
        logger.info(f"Type : Dictionnaire avec {len(weights_info)} clés")
        for key, value in weights_info.items():
            if isinstance(value, (int, float, str, bool)):
                logger.info(f"  {key}: {value}")
            elif isinstance(value, (list, np.ndarray)):
                logger.info(f"  {key}: {type(value).__name__} de longueur {len(value)}")
            else:
                logger.info(f"  {key}: {type(value).__name__}")
    else:
        logger.info(f"Type : {type(weights_info).__name__}")
        logger.info(f"Contenu : {weights_info}")
    
    return weights_info


def check_target_classes(data_path: Path = DEFAULT_DATA_PATH) -> np.ndarray:
    """
    Affiche les classes uniques dans Y_train_CVw08PX.csv.
    
    Args:
        data_path: Chemin vers le répertoire contenant les données
        
    Returns:
        Array numpy des classes uniques
        
    Raises:
        FileNotFoundError: Si le fichier Y_train n'existe pas
        KeyError: Si la colonne 'prdtypecode' n'existe pas
    """
    target_path = data_path / "Y_train_CVw08PX.csv"
    verify_file_exists_and_not_empty(target_path)
    
    target = pd.read_csv(target_path)
    
    if "prdtypecode" not in target.columns:
        raise KeyError(f"Colonne 'prdtypecode' manquante. Colonnes disponibles : {target.columns.tolist()}")
    
    unique_classes = target["prdtypecode"].unique()
    
    logger.info("\n=== Classes uniques dans Y_train_CVw08PX.csv ===")
    logger.info(f"Classes: {unique_classes}")
    logger.info(f"Nombre de classes uniques : {len(unique_classes)}")
    
    return unique_classes


def load_models(model_path: Path = DEFAULT_MODEL_PATH) -> Tuple[keras.Model, keras.Model, keras.Model]:
    """
    Charge tous les modèles depuis le répertoire spécifié.
    
    Args:
        model_path: Chemin vers le répertoire contenant les modèles
        
    Returns:
        Tuple contenant (lstm_model, vgg16_model, concatenate_model)
        
    Raises:
        FileNotFoundError: Si un modèle est manquant
    """
    logger.info("Chargement des modèles...")
    
    lstm_path = model_path / "best_lstm_model.h5"
    vgg16_path = model_path / "best_vgg16_model.h5"
    concatenate_path = model_path / "concatenate.h5"
    
    # Vérifier que tous les modèles existent
    for model_file in [lstm_path, vgg16_path, concatenate_path]:
        verify_file_exists_and_not_empty(model_file)
    
    lstm = keras.models.load_model(lstm_path)
    vgg16 = keras.models.load_model(vgg16_path)
    concatenate = keras.models.load_model(concatenate_path)
    
    logger.info("✅ Tous les modèles chargés avec succès")
    
    return lstm, vgg16, concatenate


def check_model_outputs(lstm: keras.Model, vgg16: keras.Model, concatenate: keras.Model) -> None:
    """
    Affiche la forme de sortie des modèles.
    
    Args:
        lstm: Modèle LSTM
        vgg16: Modèle VGG16
        concatenate: Modèle de concaténation
    """
    logger.info("\n=== Sortie des modèles ===")
    logger.info(f"Sortie du modèle LSTM : {lstm.output_shape}")
    logger.info(f"Sortie du modèle VGG16 : {vgg16.output_shape}")
    logger.info(f"Sortie du modèle concatenate : {concatenate.output_shape}")


def check_model_inputs(lstm: keras.Model, vgg16: keras.Model, concatenate: keras.Model) -> None:
    """
    Affiche la forme d'entrée des modèles.
    
    Args:
        lstm: Modèle LSTM
        vgg16: Modèle VGG16
        concatenate: Modèle de concaténation
    """
    logger.info("\n=== Entrées des modèles ===")
    
    # LSTM
    if isinstance(lstm.input, list):
        logger.info(f"LSTM - Nombre d'entrées : {len(lstm.input)}")
        for i, inp in enumerate(lstm.input):
            logger.info(f"  Entrée {i+1} : {inp.name}, shape={inp.shape}")
    else:
        logger.info(f"LSTM - Entrée unique : {lstm.input.name}, shape={lstm.input.shape}")
    
    # VGG16
    if isinstance(vgg16.input, list):
        logger.info(f"VGG16 - Nombre d'entrées : {len(vgg16.input)}")
        for i, inp in enumerate(vgg16.input):
            logger.info(f"  Entrée {i+1} : {inp.name}, shape={inp.shape}")
    else:
        logger.info(f"VGG16 - Entrée unique : {vgg16.input.name}, shape={vgg16.input.shape}")
    
    # Concatenate
    if isinstance(concatenate.input, list):
        logger.info(f"Concatenate - Nombre d'entrées : {len(concatenate.input)}")
        for i, inp in enumerate(concatenate.input):
            logger.info(f"  Entrée {i+1} : {inp.name}, shape={inp.shape}")
    else:
        logger.info(f"Concatenate - Entrée unique : {concatenate.input.name}, shape={concatenate.input.shape}")


def verify_preprocessing(output_path: Path = DEFAULT_DATA_PATH) -> None:
    """
    Vérifie que les fichiers prétraités existent et ne sont pas vides.
    
    Args:
        output_path: Chemin vers le répertoire des données prétraitées
        
    Raises:
        FileNotFoundError: Si un fichier est manquant
        ValueError: Si un fichier est vide
    """
    logger.info("\n=== Vérification du prétraitement ===")
    
    for file_name in EXPECTED_PREPROCESSED_FILES:
        file_path = output_path / file_name
        verify_file_exists_and_not_empty(file_path)
        
        # Afficher quelques informations sur le fichier
        df = pd.read_csv(file_path)
        logger.info(f"✅ {file_name} : {len(df)} lignes, {len(df.columns)} colonnes")
    
    logger.info("✅ Test de prétraitement réussi !")


def verify_training(model_path: Path = DEFAULT_MODEL_PATH) -> None:
    """
    Vérifie que les modèles sont générés et ne sont pas vides.
    
    Args:
        model_path: Chemin vers le répertoire des modèles
        
    Raises:
        FileNotFoundError: Si un modèle est manquant
        ValueError: Si un modèle est vide
    """
    logger.info("\n=== Vérification de l'entraînement ===")
    
    for model_name in EXPECTED_MODELS:
        model_file = model_path / model_name
        verify_file_exists_and_not_empty(model_file)
        size_kb = model_file.stat().st_size / 1024
        logger.info(f"✅ {model_name} : {size_kb:.2f} KB")
    
    logger.info("✅ Test d'entraînement réussi !")


def verify_pickle_files(model_path: Path = DEFAULT_MODEL_PATH) -> None:
    """
    Vérifie que les fichiers pickle sont générés et ne sont pas vides.
    
    Args:
        model_path: Chemin vers le répertoire des modèles
        
    Raises:
        FileNotFoundError: Si un fichier pickle est manquant
        ValueError: Si un fichier pickle est vide
    """
    logger.info("\n=== Vérification des fichiers pickle ===")
    
    for pickle_name in EXPECTED_PICKLE_FILES:
        pickle_file = model_path / pickle_name
        verify_file_exists_and_not_empty(pickle_file)
        size_kb = pickle_file.stat().st_size / 1024
        logger.info(f"✅ {pickle_name} : {size_kb:.2f} KB")
    
    logger.info("✅ Test des fichiers pickle réussi !")


def main(
    model_path: Path = DEFAULT_MODEL_PATH,
    data_path: Path = DEFAULT_DATA_PATH
) -> None:
    """
    Fonction principale pour exécuter tous les tests et vérifications.
    
    Args:
        model_path: Chemin vers le répertoire des modèles
        data_path: Chemin vers le répertoire des données
    """
    try:
        logger.info("="*60)
        logger.info("DIAGNOSTIC DU PIPELINE ML")
        logger.info("="*60)
        
        # 1. Vérifier le mapper
        logger.info("\nÉtape 1/5 : Vérification du mapper")
        mapper = check_mapper(model_path / "mapper.pkl")
        
        # 2. Vérifier best_weights.pkl
        logger.info("\nÉtape 2/5 : Vérification des poids")
        weights_info = check_best_weights(model_path / "best_weights.pkl")
        
        # 3. Vérifier les classes dans Y_train_CVw08PX.csv
        logger.info("\nÉtape 3/5 : Vérification des classes cibles")
        unique_classes = check_target_classes(data_path)
        
        # 4. Charger les modèles
        logger.info("\nÉtape 4/5 : Chargement des modèles")
        lstm, vgg16, concatenate = load_models(model_path)
        
        # 5. Vérifier la structure des modèles
        logger.info("\nÉtape 5/5 : Vérification de la structure des modèles")
        check_model_inputs(lstm, vgg16, concatenate)
        check_model_outputs(lstm, vgg16, concatenate)
        
        # Vérifications supplémentaires
        verify_preprocessing(data_path)
        verify_training(model_path)
        verify_pickle_files(model_path)
        
        logger.info("\n" + "="*60)
        logger.info("🎉 DIAGNOSTIC COMPLET TERMINÉ AVEC SUCCÈS !")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"\n❌ Erreur critique : {e}", exc_info=True)
        raise


if __name__ == "__main__":
    # Configuration personnalisable via variables d'environnement
    MODEL_PATH = Path(os.getenv("MODEL_PATH", "models"))
    DATA_PATH = Path(os.getenv("DATA_PATH", "data/preprocessed"))
    
    main(
        model_path=MODEL_PATH,
        data_path=DATA_PATH
    )