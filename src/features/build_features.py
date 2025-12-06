import pandas as pd
import nltk
from bs4 import BeautifulSoup
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import pickle
import math
import os
from pathlib import Path
import json

nltk.download('punkt_tab')

def _ensure_nltk():
    nltd = os.environ.get("NLTK_DATA")  # ex: /app/nltk_data
    needed = [
        ("punkt",    "tokenizers/punkt"),
        ("stopwords","corpora/stopwords"),
        ("wordnet",  "corpora/wordnet"),  # requis par WordNetLemmatizer
    ]
    for pkg, res in needed:
        try:
            nltk.data.find(res)
        except LookupError:
            nltk.download(pkg, download_dir=nltd)

class DataImporter:
    def __init__(self, filepath="data/preprocessed"):
        self.filepath = filepath

    def load_data(self):
        data = pd.read_csv(f"{self.filepath}/X_train_update.csv")
        data["description"] = data["designation"] + str(data["description"])
        data = data.drop(["Unnamed: 0", "designation"], axis=1)

        target = pd.read_csv(f"{self.filepath}/Y_train_CVw08PX.csv")
        target = target.drop(["Unnamed: 0"], axis=1)

        # Créer un mappage où les clés sont les indices (0 à 26) et les valeurs sont les identifiants de classe réels
        modalite_mapping = {i: modalite for i, modalite in enumerate(target["prdtypecode"].unique())}

        # Sauvegarder le mapper
        with open("models/mapper.pkl", "wb") as fichier:
            pickle.dump(modalite_mapping, fichier)

        # Remplacer les identifiants de classe par des indices (0 à 26) dans target["prdtypecode"]
        # Inverser le mapper pour le remplacement : {identifiant_de_classe: indice}
        reverse_modalite_mapping = {modalite: i for i, modalite in enumerate(target["prdtypecode"].unique())}
        target["prdtypecode"] = target["prdtypecode"].replace(reverse_modalite_mapping)

        df = pd.concat([data, target], axis=1)
        return df


    def split_train_test(self, df, samples_per_class=None, mode='initial', save_used_indices=True):
        """
        Split data into train/val/test sets and save used indices for later drift simulation.
        
        Args:
            df: DataFrame with columns including 'prdtypecode', 'description', 'productid', 'imageid'
            samples_per_class: Number of samples per class for training set
                              - Si None et mode='initial': 600 (défaut)
                              - Si None et mode='retrain': max disponible (après réservation validation)
            mode: 'initial' ou 'retrain' - détermine le comportement par défaut
            save_used_indices: If True, saves the indices used for train and val
        
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        
        val_samples_per_class = 50  # TOUJOURS 50 pour validation
        
        print(f"\n{'='*60}")
        print(f"DÉBUT DU SPLIT TRAIN/VAL/TEST - Mode: {mode.upper()}")
        print(f"{'='*60}")
        
        grouped_data = df.groupby("prdtypecode")
        
        # Calculer samples_per_class si non spécifié
        if samples_per_class is None:
            if mode == 'initial':
                samples_per_class = 600
                print(f"Mode initial : utilisation de {samples_per_class} échantillons/classe pour train")
            elif mode == 'retrain':
                # Utiliser tout le dataset disponible moins la validation
                min_samples_per_class = df['prdtypecode'].value_counts().min()
                samples_per_class = min_samples_per_class - val_samples_per_class
                print(f"Mode retrain : utilisation de {samples_per_class} échantillons/classe pour train")
                print(f"  (calculé: min_samples={min_samples_per_class} - validation={val_samples_per_class})")
        
        print(f"Nombre de classes: {len(grouped_data)}")
        print(f"Échantillons par classe pour train: {samples_per_class}")
        print(f"Échantillons par classe pour validation: {val_samples_per_class}")

        X_train_samples = []
        X_test_samples = []
        train_indices = []  # Pour sauvegarder les index pris pour le train

        for class_label, group in grouped_data:
            print(f"  Classe {class_label}: {len(group)} échantillons")
            samples = group.sample(n=samples_per_class, random_state=42)
            X_train_samples.append(samples)
            train_indices.extend(samples.index.tolist())  # Sauvegarder les index

            remaining_samples = group.drop(samples.index)
            X_test_samples.append(remaining_samples)

        X_train = pd.concat(X_train_samples)
        X_test = pd.concat(X_test_samples)

        X_train = X_train.sample(frac=1, random_state=42).reset_index(drop=True)
        X_test = X_test.sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"\nTaille X_train: {len(X_train)}")
        print(f"Taille X_test (avant validation): {len(X_test)}")

        y_train = X_train["prdtypecode"]
        X_train = X_train.drop(["prdtypecode"], axis=1)

        y_test = X_test["prdtypecode"]
        X_test = X_test.drop(["prdtypecode"], axis=1)

        # Extraction de l'ensemble de validation
        val_samples_per_class = 50

        grouped_data_test = pd.concat([X_test, y_test], axis=1).groupby("prdtypecode")

        X_val_samples = []
        y_val_samples = []
        val_indices = []  # Pour sauvegarder les index pris pour le val

        print(f"\n{'='*60}")
        print("EXTRACTION DE L'ENSEMBLE DE VALIDATION")
        print(f"{'='*60}")
        print(f"Échantillons par classe pour validation: {val_samples_per_class}")

        # On doit récupérer les index originaux avant le reset_index
        # Pour cela, on repart du df original et on trouve les index correspondants
        X_test_with_original_idx = pd.concat([X_test, y_test], axis=1)
        
        for class_label, group in grouped_data_test:
            samples = group.sample(n=val_samples_per_class, random_state=42)
            X_val_samples.append(samples[["description", "productid", "imageid"]])
            y_val_samples.append(samples["prdtypecode"])
            
            # Trouver les index originaux dans df
            # On utilise productid comme clé unique pour retrouver les index originaux
            for _, row in samples.iterrows():
                original_idx = df[(df['productid'] == row['productid']) & 
                                (df['imageid'] == row['imageid'])].index
                if len(original_idx) > 0:
                    val_indices.extend(original_idx.tolist())

        X_val = pd.concat(X_val_samples)
        y_val = pd.concat(y_val_samples)

        X_val = X_val.sample(frac=1, random_state=42).reset_index(drop=True)
        y_val = y_val.sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"Taille X_val: {len(X_val)}")
        print(f"Taille X_test (finale): {len(X_test) - len(X_val)}")

        # Sauvegarder les index utilisés
        if save_used_indices:
            print(f"\n{'='*60}")
            print("SAUVEGARDE DES INDEX UTILISÉS")
            print(f"{'='*60}")
            
            used_indices = {
                'train_indices': train_indices,
                'val_indices': val_indices,
                'total_used': len(train_indices) + len(val_indices)
            }
            
            # Créer le dossier si nécessaire
            indices_dir = Path("data/simulated_weeks")
            indices_dir.mkdir(exist_ok=True)
            
            # Sauvegarder en JSON
            with open(indices_dir / "used_indices.json", 'w') as f:
                json.dump(used_indices, f, indent=2)
            
            print(f"  ✓ Index du train sauvegardés: {len(train_indices)}")
            print(f"  ✓ Index du val sauvegardés: {len(val_indices)}")
            print(f"  ✓ Total index utilisés: {len(train_indices) + len(val_indices)}")
            print(f"  ✓ Fichier: data_indices/used_indices.json")
            print(f"\n  Dataset original: {len(df)} échantillons")
            print(f"  Disponibles pour semaines: {len(df) - len(train_indices) - len(val_indices)} échantillons")

        return X_train, X_val, X_test, y_train, y_val, y_test


class ImagePreprocessor:
    def __init__(self, filepath="data/preprocessed/image_train"):
        self.filepath = filepath
       
   

    def preprocess_images_in_df(self, df):
        df["image_path"] = (
            f"{self.filepath}/image_"
            + df["imageid"].astype(str)
            + "_product_"
            + df["productid"].astype(str)
            + ".jpg"
        )


class TextPreprocessor:
    def __init__(self):
        _ensure_nltk()
        #nltk.download("punkt")
        #nltk.download("stopwords")
        #nltk.download("wordnet")
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(
            stopwords.words("french")
        )  # Vous pouvez choisir une autre langue si nécessaire

    def preprocess_text(self, text):

        if isinstance(text, float) and math.isnan(text):
            return ""
        # Supprimer les balises HTML
        text = BeautifulSoup(text, "html.parser").get_text()

        # Supprimer les caractères non alphabétiques
        text = re.sub(r"[^a-zA-Z]", " ", text)

        # Tokenization
        words = word_tokenize(text.lower())

        # Suppression des stopwords et lemmatisation
        filtered_words = [
            self.lemmatizer.lemmatize(word)
            for word in words
            if word not in self.stop_words
        ]

        return " ".join(filtered_words[:10])

    def preprocess_text_in_df(self, df, columns):
        for column in columns:
            df[column] = df[column].apply(self.preprocess_text)
