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

# Déplacer le téléchargement NLTK dans _ensure_nltk()

def _ensure_nltk():
    """Assure que les données NLTK nécessaires sont disponibles."""
    nltd = os.environ.get("NLTK_DATA", "/usr/local/share/nltk_data")
    
    # Essayer d'importer les ressources nécessaires directement
    try:
        from nltk.tokenize import word_tokenize
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        
        # Test simple pour vérifier que tout fonctionne
        word_tokenize("test")
        stopwords.words('french')
        WordNetLemmatizer()
        print("✅ Toutes les ressources NLTK sont disponibles")
        
    except Exception as e:
        print(f"⚠️  Problème avec les ressources NLTK: {e}")
        
        # Essayer de télécharger les ressources manquantes
        packages_to_try = ['punkt', 'punkt_tab', 'stopwords', 'wordnet']
        for pkg in packages_to_try:
            try:
                nltk.download(pkg, download_dir=nltd, quiet=True)
            except:
                pass  # Ignorer les échecs silencieusement

class DataImporter:
    def __init__(self, filepath="data/preprocessed", models_dir="models"):
        self.filepath = filepath
        self.models_dir = models_dir

    def load_data(self):
        print(f"▶️ load_data")
        data = pd.read_csv(f"{self.filepath}/X_train_update.csv")
        data["description"] = data["designation"] + str(data["description"])
        data = data.drop(["Unnamed: 0", "designation"], axis=1)

        target = pd.read_csv(f"{self.filepath}/Y_train_CVw08PX.csv")
        target = target.drop(["Unnamed: 0"], axis=1)
        modalite_mapping = {
            modalite: i for i, modalite in enumerate(target["prdtypecode"].unique())
        }
        target["prdtypecode"] = target["prdtypecode"].replace(modalite_mapping)

        # Créer le dossier models s'il n'existe pas
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Créer le mapper inversé pour les prédictions (indice -> nom de classe)
        inverse_mapper = {str(i): modalite for modalite, i in modalite_mapping.items()}
        
        mapper_path = os.path.join(self.models_dir, "mapper.pkl")
        print(f"▶️  Sauvegarde mapper → {mapper_path}")
        
        try:
            with open(mapper_path, "wb") as fichier:
                pickle.dump(inverse_mapper, fichier)
            print("✅ Mapper PKL sauvegardé avec succès")
            print(f"✅ Mapper contient {len(inverse_mapper)} classes : {list(inverse_mapper.keys())}")
            
            
        except Exception as e:
            print(f"❌ Erreur lors de la sauvegarde du mapper: {e}")

        df = pd.concat([data, target], axis=1)

        return df

    def split_train_test(self, df, samples_per_class=600):

        grouped_data = df.groupby("prdtypecode")

        X_train_samples = []
        X_test_samples = []

        for _, group in grouped_data:
            samples = group.sample(n=samples_per_class, random_state=42)
            X_train_samples.append(samples)

            remaining_samples = group.drop(samples.index)
            X_test_samples.append(remaining_samples)

        X_train = pd.concat(X_train_samples)
        X_test = pd.concat(X_test_samples)

        X_train = X_train.sample(frac=1, random_state=42).reset_index(drop=True)
        X_test = X_test.sample(frac=1, random_state=42).reset_index(drop=True)

        y_train = X_train["prdtypecode"]
        X_train = X_train.drop(["prdtypecode"], axis=1)

        y_test = X_test["prdtypecode"]
        X_test = X_test.drop(["prdtypecode"], axis=1)

        val_samples_per_class = 50

        grouped_data_test = pd.concat([X_test, y_test], axis=1).groupby("prdtypecode")

        X_val_samples = []
        y_val_samples = []

        for _, group in grouped_data_test:
            samples = group.sample(n=val_samples_per_class, random_state=42)
            X_val_samples.append(samples[["description", "productid", "imageid"]])
            y_val_samples.append(samples["prdtypecode"])

        X_val = pd.concat(X_val_samples)
        y_val = pd.concat(y_val_samples)

        X_val = X_val.sample(frac=1, random_state=42).reset_index(drop=True)
        y_val = y_val.sample(frac=1, random_state=42).reset_index(drop=True)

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
