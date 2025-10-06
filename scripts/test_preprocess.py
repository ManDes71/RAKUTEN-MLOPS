import pandas as pd
import os
import argparse
import subprocess

def run_cmd(cmd: str):
    """Exécute une commande shell et lève une erreur si exit code != 0"""
    print(f"▶️  Exécution : {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"❌ Erreur lors de l'exécution du docker preprocessing :\n{result.stderr}")
    return result

def test_preprocess(input_path, output_path):
    # Vérifier que le preprocessing a été exécuté correctement
    # (pas besoin de relancer le container, il a déjà été exécuté par le pipeline)
    
    print(f"🔍 Vérification du preprocessing dans {output_path}")
    
    # Vérifier que les fichiers prétraités existent
    expected_files = ["X_train_update.csv", "X_test_update.csv", "Y_train_CVw08PX.csv"]
    for file in expected_files:
        file_path = os.path.join(output_path, file)
        assert os.path.exists(file_path), f"❌ Le fichier {file} est manquant dans {output_path} !"
        assert os.path.getsize(file_path) > 0, f"❌ Le fichier {file} est vide !"
    
    print(f"✅ Test preprocessing réussi : {len(expected_files)} fichiers trouvés")

    # Vérifier un contenu minimal
    df = pd.read_csv(os.path.join(output_path, "X_train_update.csv"))
    assert not df.empty, "❌ X_train_update.csv est vide après lecture !"
    print("✅ Test de prétraitement réussi !")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw", help="Chemin des données brutes.")
    parser.add_argument("--output", default="data/preprocessed", help="Chemin de sortie pour les données prétraitées.")
    args = parser.parse_args()

    test_preprocess(args.input, args.output)