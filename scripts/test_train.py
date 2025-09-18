import os
import argparse

def test_train(data_path, model_path):
    # Exécuter le docker d'entraînement
    cmd = f"docker run --rm \
        -v {data_path}:/app/data/preprocessed \
        -v {model_path}:/app/models \
        docker-train"
    print(f"Exécution : {cmd}")
    os.system(cmd)

    # Vérifier que les modèles sont générés
    expected_models = ["best_lstm_model.h5", "best_vgg16_model.h5", "concatenate.h5"]
    for model in expected_models:
        model_path_full = os.path.join(model_path, model)
        assert os.path.exists(model_path_full), f"Le modèle {model} n'a pas été généré dans {model_path} !"
    print("✅ Test d'entraînement réussi !")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/preprocessed", help="Chemin des données prétraitées.")
    parser.add_argument("--models", default="models", help="Chemin de sortie pour les modèles.")
    args = parser.parse_args()

    test_train(args.data, args.models)