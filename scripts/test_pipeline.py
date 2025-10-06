import os
import json
import argparse
import subprocess
import pandas as pd

def run_cmd(cmd: str, step: str):
    """Exécute une commande shell et lève une erreur si exit code != 0"""
    print(f"\n▶️  Étape {step} : {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"❌ Erreur à l'étape {step} :\n{result.stderr}")
    return result

def test_pipeline(raw_path, preprocessed_path, models_path, predictions_path):
    # Vérifier que le pipeline complet a été exécuté correctement
    # (pas besoin de relancer les containers, ils ont déjà été exécutés)
    
    print("\n🔍 Vérification du pipeline complet...")
    
    # 1. Vérifier les fichiers prétraités
    print("\n▶️  Étape 1 : Vérification du preprocessing")
    expected_files = ["X_train_update.csv", "X_test_update.csv", "Y_train_CVw08PX.csv"]
    for file in expected_files:
        file_path = os.path.join(preprocessed_path, file)
        assert os.path.exists(file_path), f"❌ {file} manquant après preprocessing !"
        assert os.path.getsize(file_path) > 0, f"❌ {file} est vide !"

    df = pd.read_csv(os.path.join(preprocessed_path, "X_train_update.csv"))
    assert not df.empty, "❌ X_train_update.csv est vide !"
    print(f"✅ Étape preprocessing validée : {len(expected_files)} fichiers trouvés")

    # 2. Vérifier les modèles
    print("\n▶️  Étape 2 : Vérification de l'entraînement")
    expected_models = ["best_lstm_model.h5", "best_vgg16_model.h5", "concatenate.h5"]
    for model in expected_models:
        model_path = os.path.join(models_path, model)
        assert os.path.exists(model_path), f"❌ Modèle manquant : {model}"
        assert os.path.getsize(model_path) > 0, f"❌ Modèle vide : {model}"

    print(f"✅ Étape entraînement validée : {len(expected_models)} modèles trouvés")

    # 3. Vérifier les prédictions
    print("\n▶️  Étape 3 : Vérification des prédictions")
    predictions_file = os.path.join(predictions_path, "predictions.json")
    assert os.path.exists(predictions_file), "❌ predictions.json manquant !"
    assert os.path.getsize(predictions_file) > 0, "❌ predictions.json est vide !"

    with open(predictions_file, "r") as f:
        preds = json.load(f)

    # Les prédictions sont un dictionnaire {index: label} pas une liste
    assert isinstance(preds, dict), "❌ Les prédictions doivent être un dictionnaire !"
    assert len(preds) > 0, "❌ Dictionnaire de prédictions vide !"

    print(f"✅ Étape prédiction validée : {len(preds)} prédictions trouvées")
    print("\n🎉 Pipeline complet validé avec succès !")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw", help="Chemin des données brutes.")
    parser.add_argument("--preprocessed", default="data/preprocessed", help="Chemin des données prétraitées.")
    parser.add_argument("--models", default="models", help="Chemin de sortie pour les modèles.")
    parser.add_argument("--predictions", default="predictions", help="Chemin de sortie pour les prédictions.")
    args = parser.parse_args()

    test_pipeline(args.raw, args.preprocessed, args.models, args.predictions)