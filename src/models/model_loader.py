import os, json, pickle, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences
from typing import Optional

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
        # Au moins le tokenizer doit être chargé
        return bool(self._loaded and self.tokenizer)

    # ---------- chargement ----------
    def _load_tokenizer(self):
        p = os.path.join(self.models_dir, "tokenizer_config.json")
        with open(p, "r", encoding="utf-8") as f:
            self.tokenizer = keras.preprocessing.text.tokenizer_from_json(f.read())

    def _load_models(self):
        try:
            lstm_path = os.path.join(self.models_dir, "best_lstm_model.keras")
            if os.path.exists(lstm_path):
                self.lstm = keras.models.load_model(lstm_path, compile=False)
                print(f"✅ LSTM model loaded from {lstm_path}")
            else:
                print(f"⚠️  LSTM model not found at {lstm_path}")
                self.lstm = None
        except Exception as e:
            print(f"❌ Failed to load LSTM model: {e}")
            self.lstm = None
        
        try:
            # Essayer avec mobilenetv2 d'abord (nouveau modèle)
            mobilenet_path = os.path.join(self.models_dir, "best_mobilenetv2_model.keras")
            vgg16_path = os.path.join(self.models_dir, "best_vgg16_model.keras")
            
            if os.path.exists(mobilenet_path):
                self.vgg16 = keras.models.load_model(mobilenet_path, compile=False)
                print(f"✅ MobileNetV2 model loaded from {mobilenet_path}")
            elif os.path.exists(vgg16_path):
                self.vgg16 = keras.models.load_model(vgg16_path, compile=False)
                print(f"✅ VGG16 model loaded from {vgg16_path}")
            else:
                print(f"⚠️  Image model not found at {mobilenet_path} or {vgg16_path}")
                self.vgg16 = None
        except Exception as e:
            print(f"❌ Failed to load image model: {e}")
            self.vgg16 = None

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
        print("🔄 Loading models...")
        # GPU memory growth si dispo (inoffensif sans GPU)
        try:
            for g in tf.config.list_physical_devices('GPU'):
                tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
        
        try:
            self._load_tokenizer()
        except Exception as e:
            print(f"❌ Failed to load tokenizer: {e}")
            raise  # Le tokenizer est obligatoire
        
        # Les modèles peuvent échouer, on continue quand même
        self._load_models()
        
        try:
            self._load_best_weights()
        except Exception as e:
            print(f"⚠️  Failed to load best_weights, using defaults: {e}")
            self.best_weights = (0.5, 0.5)
        
        try:
            self._load_mapper()
        except Exception as e:
            print(f"⚠️  Failed to load mapper: {e}")
            self.mapper = {}
        
        try:
            self._load_nomenclature()
        except Exception as e:
            print(f"⚠️  Failed to load nomenclature: {e}")
            self.nomenclature = {}
        
        self._loaded = True
        print(f"✅ Model loader initialized (LSTM: {self.lstm is not None}, Image: {self.vgg16 is not None})")

    # ---------- prédictions internes ----------
    def _predict_text_proba(self, text: str, maxlen: int = DEFAULT_MAXLEN) -> np.ndarray:
        if self.lstm is None:
            raise RuntimeError("LSTM model not loaded. Cannot predict text.")
        seq = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=maxlen, padding="post", truncating="post")
        return self.lstm.predict(padded, batch_size=64, verbose=0)[0]

    def _predict_image_proba(self, img_arr: np.ndarray) -> np.ndarray:
        if self.vgg16 is None:
            raise RuntimeError("Image model not loaded. Cannot predict image.")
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

    def _combine(self, p_text: Optional[np.ndarray], p_img: Optional[np.ndarray]) -> np.ndarray:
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

    def predict_multimodal(self, processed_text: Optional[str], processed_image: Optional[np.ndarray]):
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
