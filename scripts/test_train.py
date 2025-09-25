import os
import argparse
import subprocess

def run_cmd(cmd: str):
    print(f"▶️  Exécution : {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"❌ Erreur lors de l'entraînement :\n{result.stderr}")
    return result

def test_train(data_path, model_path):
    # Exécuter le docker d'entraînement
    cmd = (
        f"docker run --rm "
        f"-v {data_path}:/app/data/preprocessed "
        f"-v {model_path}:/app/models "
        f"docker-train"
    )
    run_cmd(cmd)

    # Vérifier que les modèles sont générés
    expected_models = ["best_lstm_model.h5", "best_vgg16_model.h5", "concatenate.h5"]
    for model in expected_models:
        model_path_full = os.path.join(model_path, model)
        assert os.path.exists(model_path_full), f"❌ Modèle manquant : {model}"
        assert os.path.getsize(model_path_full) > 0, f"❌ Modèle {model} vide !"

    print("✅ Test d'entraînement réussi !")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/preprocessed", help="Chemin des données prétraitées.")
    parser.add_argument("--models", default="models", help="Chemin de sortie pour les modèles.")
    args = parser.parse_args()

    test_train(args.data, args.models)