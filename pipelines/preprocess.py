import os
import shutil
import pickle, argparse
import json
import subprocess
from pathlib import Path

# 1) import / copy
from src.data.import_raw_data import main as import_raw_main  # va remplir data/raw
# 2) features
from src.features.build_features import DataImporter, TextPreprocessor, ImagePreprocessor

RAW_DIR = os.environ.get("RAW_DIR", "data/raw")
PREPROC_DIR = os.environ.get("PREPROC_DIR", "data/preprocessed")
ARTIFACTS_DIR = os.environ.get("ARTIFACTS_DIR", "artifacts")
MODELS_DIR = os.environ.get("MODELS_DIR", "models")


def ensure_dirs(clean_preproc: bool = False):
    """Crée les dossiers de base. Nettoie PREPROC_DIR seulement si demandé."""
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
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
    # 🔍 VÉRIFICATION APRÈS COPIE
    print(f"🔍 Fichiers dans {PREPROC_DIR} après copie :")
    if os.path.exists(PREPROC_DIR):
        for item in os.listdir(PREPROC_DIR):
            item_path = os.path.join(PREPROC_DIR, item)
            if os.path.isfile(item_path):
                size = os.path.getsize(item_path)
                print(f"   - {item} ({size} bytes)")
            else:
                print(f"   - {item}/ (dossier)")

def step_3_build_features_and_dump():
    # Charge depuis data/preprocessed, split et prétraite (texte + images), puis sauvegarde artefacts
    print(f"▶️  Features → artifacts ({ARTIFACTS_DIR})")
    print(f"▶️  Features → modeles ({MODELS_DIR})")
    importer = DataImporter(filepath=PREPROC_DIR, models_dir=MODELS_DIR)
    df = importer.load_data()  # écrit models/mapper.pkl au passage
    X_train, X_val, X_test, y_train, y_val, y_test = importer.split_train_test(df)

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
    
    # 🔍 VÉRIFICATION FINALE
    print(f"🔍 État final de {PREPROC_DIR} :")
    if os.path.exists(PREPROC_DIR):
        for item in os.listdir(PREPROC_DIR):
            item_path = os.path.join(PREPROC_DIR, item)
            if os.path.isfile(item_path):
                size = os.path.getsize(item_path)
                print(f"   - {item} ({size} bytes)")
            else:
                print(f"   - {item}/ (dossier)")
    
    x_train_path = os.path.join(PREPROC_DIR, "X_train_update.csv")
    if os.path.exists(x_train_path):
        print(f"✅ X_train_update.csv existe ({os.path.getsize(x_train_path)} bytes)")
    else:
        print(f"❌ X_train_update.csv MANQUANT !")

def main():
    parser = argparse.ArgumentParser(description="Preprocessing pipeline")
    parser.add_argument("step", nargs="?", default="all",
                        choices=["all","import","copy","features","2","3"],
                        help="Etape à exécuter")
    args = parser.parse_args()

    clean_preproc = args.step in ("all", "copy", "2")
    print("clean_preproc : ",clean_preproc)
    ensure_dirs(clean_preproc=clean_preproc)

    #if args.step in ("all","import"):
    #    step_1_import()
    if args.step in ("all","copy","2"):
        step_2_copy_raw_to_preprocessed()
    if args.step in ("all","features","3"):
        # safe-guard: s’assurer que PREPROC_DIR existe pour 'features' seul
        if not os.path.isdir(PREPROC_DIR):
            raise SystemExit(f" {PREPROC_DIR} introuvable. Lance d'abord 'copy'.")
        step_3_build_features_and_dump()

    
if __name__ == "__main__":
    main()
