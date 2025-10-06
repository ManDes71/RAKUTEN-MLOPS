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

def test_predict(data_path, model_path, predictions_path):
    # Vérifier que la prédiction a été exécutée correctement
    # (pas besoin de relancer le container, il a déjà été exécuté par le pipeline)
    
    print(f"🔍 Vérification des prédictions dans {predictions_path}")
    
    # Vérifier que les prédictions sont générées
    predictions_file = os.path.join(predictions_path, "predictions.json")
    assert os.path.exists(predictions_file), f"❌ Le fichier {predictions_file} n'a pas été généré !"
    assert os.path.getsize(predictions_file) > 0, "❌ Le fichier de prédictions est vide !"

    # Charger et valider les prédictions
    with open(predictions_file, "r") as f:
        predictions = json.load(f)

    # 🔍 TRACES DE DEBUG
    print(f"🔍 Type des prédictions : {type(predictions)}")
    print(f"🔍 Contenu des prédictions (extrait) : {str(predictions)[:500]}")
    
    if isinstance(predictions, dict):
        print(f"🔍 C'est un dictionnaire avec {len(predictions)} clés")
        print(f"🔍 Premières clés : {list(predictions.keys())[:10]}")
        print(f"🔍 Premières valeurs : {list(predictions.values())[:10]}")
        print(f"🔍 Types des valeurs : {[type(v).__name__ for v in list(predictions.values())[:5]]}")
        
        # Accepter le format dictionnaire pour l'instant
        assert len(predictions) > 0, "❌ Dictionnaire de prédictions vide !"
        print("✅ Format dictionnaire accepté (clé: index, valeur: prédiction)")
        
    elif isinstance(predictions, list):
        print(f"🔍 C'est une liste avec {len(predictions)} éléments")
        if len(predictions) > 0:
            print(f"🔍 Premier élément : {predictions[0]}")
        
        assert len(predictions) > 0, "❌ Liste de prédictions vide !"
        assert all("label" in p for p in predictions), "❌ Certaines prédictions n'ont pas de champ 'label' !"
        print("✅ Format liste validé")
    else:
        raise AssertionError(f"❌ Format de prédictions invalide : {type(predictions)}")

    print("✅ Test de prédiction réussi !")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/preprocessed", help="Chemin des données prétraitées.")
    parser.add_argument("--models", default="models", help="Chemin des modèles.")
    parser.add_argument("--output", default="predictions", help="Chemin de sortie pour les prédictions.")
    args = parser.parse_args()

    test_predict(args.data, args.models, args.output)