import os
import json
import argparse
import subprocess

def run_cmd(cmd: str):
    print(f"▶️  Exécution : {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"❌ Erreur lors de la prédiction :\n{result.stderr}")
    return result

def test_predict(data_path, model_path, output_path):
    # Exécuter le docker de prédiction
    cmd = (
        f"docker run --rm "
        f"-v {data_path}:/app/data/preprocessed "
        f"-v {model_path}:/app/models "
        f"-v {output_path}:/app/predictions "
        f"docker-predict"
    )
    run_cmd(cmd)

    # Vérifier que les prédictions sont générées
    predictions_path = os.path.join(output_path, "predictions.json")
    assert os.path.exists(predictions_path), f"❌ Le fichier {predictions_path} n'a pas été généré !"
    assert os.path.getsize(predictions_path) > 0, "❌ Le fichier de prédictions est vide !"

    # Charger et valider les prédictions
    with open(predictions_path, "r") as f:
        predictions = json.load(f)

    assert isinstance(predictions, list), "❌ Les prédictions doivent être une liste !"
    assert len(predictions) > 0, "❌ Liste de prédictions vide !"
    assert all("label" in p for p in predictions), "❌ Certaines prédictions n'ont pas de champ 'label' !"

    print("✅ Test de prédiction réussi !")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/preprocessed", help="Chemin des données prétraitées.")
    parser.add_argument("--models", default="models", help="Chemin des modèles.")
    parser.add_argument("--output", default="predictions", help="Chemin de sortie pour les prédictions.")
    args = parser.parse_args()

    test_predict(args.data, args.models, args.output)