import os, json, pickle, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

DEFAULT_MAXLEN = 10

class ModelLoader:
    def __init__(self, models_dir: str = "models", nomenclature_path: str = "api/nomenclature.csv"):
        self.models_dir = models_dir
        self.nomenclature_path = nomenclature_path
        self.tokenizer = None
        self.lstm = None
        self.vgg16 = None
        self.best_weights = (0.5, 0.5)  # (texte, image)
        self.mapper = {}
        self.nomenclature = {}
        self._loaded = False

    def is_loaded(self) -> bool:
        return bool(self._loaded and self.tokenizer and self.lstm and self.vgg16)

    # ---------- chargement ----------
    def _load_tokenizer(self):
        p = os.path.join(self.models_dir, "tokenizer_config.json")
        with open(p, "r", encoding="utf-8") as f:
            self.tokenizer = keras.preprocessing.text.tokenizer_from_json(f.read())

    def _load_models(self):
        self.lstm = keras.models.load_model(os.path.join(self.models_dir, "best_lstm_model.h5"))
        self.vgg16 = keras.models.load_model(os.path.join(self.models_dir, "best_vgg16_model.h5"))

    def _load_best_weights(self):
        pkl = os.path.join(self.models_dir, "best_weights.pkl")
        jsn = os.path.join(self.models_dir, "best_weights.json")
        if os.path.exists(pkl):
            with open(pkl, "rb") as f:
                bw = pickle.load(f)
        else:
            with open(jsn, "r") as f:
                bw = json.load(f)
        if isinstance(bw, (list, tuple)) and len(bw) == 2:
            self.best_weights = (float(bw[0]), float(bw[1]))
        elif isinstance(bw, dict) and "0" in bw and "1" in bw:
            self.best_weights = (float(bw["0"]), float(bw["1"]))

    def _load_mapper(self):
        pkl = os.path.join(self.models_dir, "mapper.pkl")
        jsn = os.path.join(self.models_dir, "mapper.json")
        if os.path.exists(pkl):
            with open(pkl, "rb") as f:
                self.mapper = pickle.load(f)
        else:
            with open(jsn, "r") as f:
                self.mapper = json.load(f)
                
    def _load_nomenclature(self):
        """Charge le fichier de nomenclature qui contient les descriptions des codes produits"""
        import csv
        self.nomenclature = {}
        try:
            with open(self.nomenclature_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f, delimiter=';')
                next(reader)  # Skip header
                for row in reader:
                    if len(row) >= 2:
                        self.nomenclature[row[0]] = row[1]
        except Exception as e:
            print(f"Erreur lors du chargement de la nomenclature: {str(e)}")
            self.nomenclature = {}
        print("nomenclature chargée:", len(self.nomenclature), "entrées")   
        print(self.nomenclature) 

    def load_latest_model(self):
        # GPU memory growth si dispo (inoffensif sans GPU)
        try:
            for g in tf.config.list_physical_devices('GPU'):
                tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
        self._load_tokenizer()
        self._load_models()
        self._load_best_weights()
        self._load_mapper()
        self._load_nomenclature()
        self._loaded = True

    # ---------- prédictions internes ----------
    def _predict_text_proba(self, text: str, maxlen: int = DEFAULT_MAXLEN) -> np.ndarray:
        seq = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=maxlen, padding="post", truncating="post")
        return self.lstm.predict(padded, batch_size=64, verbose=0)[0]

    def _predict_image_proba(self, img_arr: np.ndarray) -> np.ndarray:
        # On suppose déjà préprocessé (VGG16 preprocess fait en amont).
        if img_arr.ndim == 2:
            img_arr = np.stack([img_arr]*3, axis=-1)
        if img_arr.shape[-1] == 4:
            img_arr = img_arr[..., :3]
        if img_arr.shape[:2] != (224, 224):
            img_arr = tf.image.resize(img_arr, (224, 224)).numpy()
        if img_arr.dtype != np.float32:
            img_arr = img_arr.astype(np.float32)
        batch = np.expand_dims(img_arr, axis=0)
        return self.vgg16.predict(batch, verbose=0)[0]

    def _combine(self, p_text: np.ndarray | None, p_img: np.ndarray | None) -> np.ndarray:
        if p_text is not None and p_img is not None:
            a, b = self.best_weights
            return a * p_text + b * p_img
        return p_text if p_text is not None else p_img

    def _decode(self, proba: np.ndarray):
        idx = int(np.argmax(proba))
        label = self.mapper.get(str(idx), f"Classe_{idx}")
        items = list(self.nomenclature.items())
        prdtypecode ,description = items[idx]
       
        
        # Créer un dictionnaire avec les informations
        result = {
            "prediction": label,
            "prdtypecode": prdtypecode,
            "description": description
        }
        
        return result, proba

    # ---------- API publique utilisée par FastAPI ----------
    def predict_text(self, processed_text: str):
        proba = self._predict_text_proba(processed_text)
        return self._decode(proba)

    def predict_image(self, processed_image: np.ndarray):
        proba = self._predict_image_proba(processed_image)
        return self._decode(proba)

    def predict_multimodal(self, processed_text: str | None, processed_image: np.ndarray | None):
        p_text = self._predict_text_proba(processed_text) if processed_text else None
        p_img  = self._predict_image_proba(processed_image) if processed_image is not None else None
        proba = self._combine(p_text, p_img)
        return self._decode(proba)

    def get_model_info(self):
        return {
            "models_dir": self.models_dir,
            "loaded": self.is_loaded(),
            "best_weights": self.best_weights,
            "num_classes": int(self.lstm.output_shape[-1]) if self.lstm is not None else None,
        }
