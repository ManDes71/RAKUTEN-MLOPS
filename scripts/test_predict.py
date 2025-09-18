import os
import json
import argparse

def test_predict(data_path, model_path, output_path):
    # Exécuter le docker de prédiction
    cmd = f"docker run --rm \
        -v {data_path}:/app/data/preprocessed \
        -v {model_path}:/app/models \
        -v {output_path}:/app/data/preprocessed \
        docker-predict"
    print(f"Exécution : {cmd}")
    os.system(cmd)

    # Vérifier que les prédictions sont générées
    predictions_path = os.path.join(output_path, "predictions.json")
    assert os.path.exists(predictions_path), f"Le fichier {predictions_path} n'a pas été généré !"

    # Charger et valider les prédictions
    with open(predictions_path, "r") as f:
        predictions = json.load(f)
    assert len(predictions) > 0, "Aucune prédiction n'a été générée !"
    print("✅ Test de prédiction réussi !")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/preprocessed", help="Chemin des données prétraitées.")
    parser.add_argument("--models", default="models", help="Chemin des modèles.")
    parser.add_argument("--output", default="predictions", help="Chemin de sortie pour les prédictions.")
    args = parser.parse_args()

    test_predict(args.data, args.models, args.output)