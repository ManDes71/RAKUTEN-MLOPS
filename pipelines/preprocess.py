import os
import shutil
import pickle, argparse
import json
import subprocess
from pathlib import Path
import pandas as pd

# 1) import / copy
from src.data.import_raw_data import main as import_raw_main  # va remplir data/raw
# 2) features
from src.features.build_features import DataImporter, TextPreprocessor, ImagePreprocessor

RAW_DIR = os.environ.get("RAW_DIR", "data/raw")
PREPROC_DIR = os.environ.get("PREPROC_DIR", "data/preprocessed")
ARTIFACTS_DIR = os.environ.get("ARTIFACTS_DIR", "artifacts")


def ensure_dirs(clean_preproc: bool = False):
    """Crée les dossiers de base. Nettoie PREPROC_DIR seulement si demandé."""
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs("models", exist_ok=True)
    print(clean_preproc)
    if clean_preproc and os.path.exists(PREPROC_DIR):
        shutil.rmtree(PREPROC_DIR)

def check_images_presence(base_dir: str, subdir="image_train") -> tuple[bool, int]:
        img_dir = Path(base_dir) / subdir
        if not img_dir.exists() or not img_dir.is_dir():
            print(f" Dossier {img_dir} absent.")
            return False, 0
        # compte de fichiers (rapide, non récursif suffit si plat)
        count = sum(1 for p in img_dir.glob("*") if p.is_file())
        if count == 0:
            print(f" {img_dir} est vide.")
            return False, 0
        print(f" Images détectées dans {img_dir}: {count} fichiers.")
        return True, count


def step_1_import():
    # Utilise les valeurs par défaut du script (S3)
    print(f"▶️  Import S3 → {RAW_DIR}")
    import_raw_main(
        raw_data_relative_path=RAW_DIR,
        filenames=["X_test_update.csv", "X_train_update.csv", "Y_train_CVw08PX.csv"],
        bucket_folder_url=os.environ.get(
            "BUCKET_URL",
            "https://mlops-project-db.s3.eu-west-1.amazonaws.com/classification_e-commerce/",
        ),
    )

def step_2_copy_raw_to_preprocessed():
    # Appel CLI de make_dataset.py : copytree RAW_DIR -> PREPROC_DIR
    print(f"▶️  Copy {RAW_DIR} → {PREPROC_DIR}")
    subprocess.run(
        ["python", "-m", "src.data.make_dataset", RAW_DIR, PREPROC_DIR],
        check=True
    )

def step_3_build_features_and_dump():
    # Charge depuis data/preprocessed, split et prétraite (texte + images), puis sauvegarde artefacts
    print(f"▶️  Features → artifacts ({ARTIFACTS_DIR})")
    importer = DataImporter(filepath=PREPROC_DIR)
    df = importer.load_data()  # écrit models/mapper.pkl au passage
    X_train, X_val, X_test, y_train, y_val, y_test = importer.split_train_test(df)

    train_mode = os.environ.get("TRAIN_MODE", "initial")
    print(f"🔄 Mode d'entraînement détecté : {train_mode}")

    # On réinitialise le training set si on aborde la première semaine 
    # simulée (cas d'une rotation complète)
    path_state = "artifacts/simulated_weeks_state.json"
    if os.path.exists(path_state):
        with open(path_state, "r") as f:
            state = json.load(f)

    if train_mode != "initial":

        # Charger les données de la semaine précédente avec l'index original
        X_week = pd.read_csv("data/last-week/X_week.csv", index_col=0)
        y_week = pd.read_csv("data/last-week/Y_week.csv", index_col=0)
        print("next_index : ", state["next_index"])
        print(f"📅 Chargement semaine précédente : {len(X_week)} échantillons")

        # Charger les données d'entraînement existantes éventuellement additionnées de nouvelles données
        if os.path.exists(os.path.join(PREPROC_DIR,"X_train.csv")):
            X_train = pd.read_csv(os.path.join(PREPROC_DIR,"X_train.csv"))
            y_train = pd.read_csv(os.path.join(PREPROC_DIR,"y_train.csv"))
            print(f"📥 Dataset existant chargé : {X_train.shape[0]} lignes")
        else:
            print(f"⚠ Aucun dataset existant trouvé.")

        # Ajouter les nouvelles données issues de la semaine précédente 
        # via leur index d'origine au dataset existant
        print(f"🔍 Extraction des données originales via indices...")
        X_new = df.loc[X_week.index, ["description", "productid", "imageid"]]
        y_new = df.loc[y_week.index, ["prdtypecode"]]
        
        print(f"   - X_new shape: {X_new.shape}")
        print(f"   - y_new shape: {y_new.shape}")

        # Concaténer avec les données d'entraînement existantes
        old_size = len(X_train)
        X_train = pd.concat([X_train, X_new], ignore_index=True)
        y_train = pd.concat([y_train, y_new], ignore_index=True)
        new_size = len(X_train)
        
        print(f"📈 Enrichissement terminé : {old_size} -> {new_size} (+{new_size - old_size} échantillons)")
        
        # Petit check de distribution
        print("📊 Distribution des classes après enrichissement :")
        print(y_train["prdtypecode"].value_counts().sort_index().head()) # Affiche les 5 premières classes

    else:
        print("ℹ Mode initial : Pas d'enrichissement avec les données de la semaine précédente.")

    print(type(y_train))
    print(y_train.shape)
    print(y_train.head())
    if state.get("next_index") == 0:
        print("🔄 Détection d'un nouveau cycle (index 0) : Réinitialisation du dataset d'entraînement.")
        if os.path.exists(os.path.join(PREPROC_DIR,"X_train.csv")):
            os.remove(os.path.join(PREPROC_DIR,"X_train.csv"))
        if os.path.exists(os.path.join(PREPROC_DIR,"y_train.csv")):
            os.remove(os.path.join(PREPROC_DIR,"y_train.csv"))
    else:
        # On accumule les données d'entraînement
        X_train.to_csv(os.path.join(PREPROC_DIR,"X_train.csv"), index=False)
        pd.DataFrame(y_train, columns=["prdtypecode"]).to_csv(os.path.join(PREPROC_DIR,"y_train.csv"), index=True)

    text_pre = TextPreprocessor()
    img_pre  = ImagePreprocessor(filepath=os.path.join(PREPROC_DIR, "image_train"))
    
    text_pre.preprocess_text_in_df(X_train, columns=["description"])
    text_pre.preprocess_text_in_df(X_val,   columns=["description"])
    img_pre.preprocess_images_in_df(X_train)
    img_pre.preprocess_images_in_df(X_val)

    have_imgs, n_imgs = check_images_presence(PREPROC_DIR, "image_train")
    if have_imgs:
        img_pre = ImagePreprocessor(filepath=os.path.join(PREPROC_DIR, "image_train"))
        img_pre.preprocess_images_in_df(X_train)
        img_pre.preprocess_images_in_df(X_val)
    else:
        print("ℹ Pas d'images → on saute le prétraitement image (VGG sera inactif plus tard).")

    # Sauvegarde datasets pré-traités pour l’étape "modélisation"
    for name, obj in {
        "X_train.pkl": X_train,
        "X_val.pkl":   X_val,
        "y_train.pkl": y_train,
        "y_val.pkl":   y_val,
    }.items():
        with open(os.path.join(ARTIFACTS_DIR, name), "wb") as f:
            pickle.dump(obj, f)

    # Sauvegarde tokenizer si dispo (TextPreprocessor le crée côté NLTK/tokenization)
    if hasattr(text_pre, "tokenizer") and text_pre.tokenizer is not None:
        with open(os.path.join(ARTIFACTS_DIR, "tokenizer_config.json"), "w", encoding="utf-8") as f:
            f.write(text_pre.tokenizer.to_json())

    print(f" Prétraitement terminé. Artefacts dans: {ARTIFACTS_DIR}")

def main():
    parser = argparse.ArgumentParser(description="Preprocessing pipeline")
    parser.add_argument("step", nargs="?", default="all",
                        choices=["all","import","copy","features","2","3"],
                        help="Etape à exécuter")
    args = parser.parse_args()

    clean_preproc = args.step in ("all", "copy", "2")
    print("clean_preproc : ",clean_preproc)
    ensure_dirs(clean_preproc=clean_preproc)

    if args.step in ("all","import"):
        step_1_import()
    if args.step in ("all","copy","2"):
        step_2_copy_raw_to_preprocessed()
    if args.step in ("all","features","3"):
        # safe-guard: s’assurer que PREPROC_DIR existe pour 'features' seul
        if not os.path.isdir(PREPROC_DIR):
            raise SystemExit(f" {PREPROC_DIR} introuvable. Lance d'abord 'copy'.")
        step_3_build_features_and_dump()

    
if __name__ == "__main__":
    main()
