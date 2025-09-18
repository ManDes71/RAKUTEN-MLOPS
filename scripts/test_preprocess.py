import pandas as pd
import os
import argparse

def test_preprocess(input_path, output_path):
    # Exécuter le docker de prétraitement
    cmd = f"docker run --rm \
        -v {input_path}:/app/data/raw \
        -v {output_path}:/app/data/preprocessed \
        docker-preprocessing"
    print(f"Exécution : {cmd}")
    os.system(cmd)

    # Vérifier que les fichiers prétraités existent
    expected_files = ["X_train_update.csv", "X_test_update.csv", "Y_train_CVw08PX.csv"]
    for file in expected_files:
        file_path = os.path.join(output_path, file)
        assert os.path.exists(file_path), f"Le fichier {file} n'existe pas dans {output_path} !"

    # Charger un fichier pour vérifier son contenu
    df = pd.read_csv(os.path.join(output_path, "X_train_update.csv"))
    assert not df.empty, "Le fichier X_train_update.csv est vide !"
    print("✅ Test de prétraitement réussi !")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw", help="Chemin des données brutes.")
    parser.add_argument("--output", default="data/preprocessed", help="Chemin de sortie pour les données prétraitées.")
    args = parser.parse_args()

    test_preprocess(args.input, args.output)