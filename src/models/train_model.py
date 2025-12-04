import tensorflow as tf
from typing import Optional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, TensorBoard, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Input, Dense, Flatten, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pandas as pd
from sklearn.utils import resample
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from sklearn.metrics import accuracy_score
from tensorflow import keras
import mlflow
import subprocess
import pickle
import json
import logging
import os
from pathlib import Path
import uuid
import datetime

logger = logging.getLogger(__name__)

# Ensure MLflow client points to tracking server if env var is set
try:
    _mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI") or os.environ.get("MLFLOWTRACKING_URI")
    if _mlflow_uri:
        try:
            mlflow.set_tracking_uri(_mlflow_uri)
            logger.info(f"MLflow tracking URI set to {_mlflow_uri}")
        except Exception as _e:
            logger.debug(f"Failed to set mlflow tracking uri: {_e}")
except Exception:
    pass


def get_git_commit(repo_path: str = "/app") -> str:
    """Try multiple ways to get the current git commit SHA for the repository.

    Order:
    1. Environment variable `GIT_COMMIT` (useful in CI/container overrides)
    2. `git rev-parse HEAD` via subprocess (works when git binary available)
    3. Read `.git/HEAD` and resolve ref manually (works when .git copied but git binary missing)
    Returns 'unknown' on failure.
    """
    # 1) env override
    env_val = os.environ.get("GIT_COMMIT")
    if env_val:
        return env_val.strip()

    git_dir = Path(repo_path) / ".git"

    # 2) try git binary
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_path, stderr=subprocess.STDOUT)
        return out.decode("ascii").strip()
    except Exception as e:
        logger.debug(f"git rev-parse failed: {e}")

    # 3) try reading .git/HEAD
    try:
        head_file = git_dir / "HEAD"
        if head_file.exists():
            content = head_file.read_text().strip()
            if content.startswith("ref: "):
                ref_path = content.split(" ", 1)[1]
                ref_file = git_dir / ref_path
                if ref_file.exists():
                    return ref_file.read_text().strip()
                # fallback to packed-refs
                packed = git_dir / "packed-refs"
                if packed.exists():
                    for line in packed.read_text().splitlines():
                        line = line.strip()
                        if not line or line.startswith("#"):
                            continue
                        if " " in line:
                            sha, ref = line.split(" ", 1)
                            if ref == ref_path:
                                return sha.strip()
            else:
                # HEAD directly contains a SHA
                if len(content) >= 7:
                    return content.strip()
    except Exception as e:
        logger.debug(f"Reading .git/HEAD failed: {e}")

    return "unknown"


def append_experience_entry(git_commit: str,
                            accuracy_lstm: Optional[float] = None,
                            accuracy_conv: Optional[float] = None,
                            accuracy_concat: Optional[float] = None,
                            epochs: Optional[int] | None = None,
                            batch_size: Optional[int] | None = None,
                            out_path: str = "artifacts/experiences.json") -> None:
    """Append an experience entry to a cumulative JSON file.

        Entry format:
            {
                "date": ISO8601 UTC,
                "git_commit": "<sha>",
                "experience_id": "<uuid4>",
                "accuracy_lstm": float|null,
                "accuracy_conv": float|null,
                "accuracy_concat": float|null,
                "epochs": int|null,
                "batch_size": int|null
            }
    """
    entry = {
        "date": datetime.datetime.utcnow().isoformat() + "Z",
        "git_commit": git_commit,
        "experience_id": str(uuid.uuid4()),
        "accuracy_lstm": None if accuracy_lstm is None else float(accuracy_lstm),
        "accuracy_conv": None if accuracy_conv is None else float(accuracy_conv),
        "accuracy_concat": None if accuracy_concat is None else float(accuracy_concat),
        "epochs": None if epochs is None else int(epochs),
        "batch_size": None if batch_size is None else int(batch_size),
    }

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        if out_file.exists():
            try:
                data = json.loads(out_file.read_text(encoding="utf-8"))
                if not isinstance(data, list):
                    data = []
            except Exception:
                data = []
        else:
            data = []
        data.append(entry)
        out_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as e:
        logger.warning(f"Failed to append experience entry: {e}")


class TextLSTMModel:
    def __init__(self, max_words=10000, max_sequence_length=10):
        self.max_words = max_words
        self.max_sequence_length = max_sequence_length
        self.tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
        self.model = None

    def preprocess_and_fit(self, X_train, y_train, X_val, y_val, epochs: int = 5, batch_size: int = 32):
        # Récupérer l'ID du commit git
        git_commit = get_git_commit(repo_path="/app")
        if git_commit == "unknown":
            logger.warning("Git commit not found for LSTM run (get_git_commit returned 'unknown')")
       

        mlflow.set_experiment("rakuten_classification")
        with mlflow.start_run(run_name="lstm_training", log_system_metrics=True):
            mlflow.set_tag("git_commit", git_commit)
            # Tag epochs and batch_size for traceability
            try:
                mlflow.set_tag("epochs", str(epochs))
                mlflow.set_tag("batch_size", str(batch_size))
            except Exception:
                logger.debug("Failed to set epochs/batch_size tags for LSTM")
           
            # Paramètres d'entraînement (passés en argument)
            # Logger les hyperparamètres
            mlflow.log_params({
                "max_words": self.max_words,
                "max_sequence_length": self.max_sequence_length,
                "epochs": epochs,
                "batch_size": batch_size,
                "optimizer": "adam",
                "loss": "categorical_crossentropy"
            })


            self.tokenizer.fit_on_texts(X_train["description"])

            tokenizer_config = self.tokenizer.to_json()
            with open("models/tokenizer_config.json", "w", encoding="utf-8") as json_file:
                json_file.write(tokenizer_config)

            train_sequences = self.tokenizer.texts_to_sequences(X_train["description"])
            train_padded_sequences = pad_sequences(
                train_sequences,
                maxlen=self.max_sequence_length,
                padding="post",
                truncating="post",
            )

            val_sequences = self.tokenizer.texts_to_sequences(X_val["description"])
            val_padded_sequences = pad_sequences(
                val_sequences,
                maxlen=self.max_sequence_length,
                padding="post",
                truncating="post",
            )

            text_input = Input(shape=(self.max_sequence_length,))
            embedding_layer = Embedding(input_dim=self.max_words, output_dim=128)(
                text_input
            )
            lstm_layer = LSTM(128)(embedding_layer)
            output = Dense(27, activation="softmax")(lstm_layer)

            self.model = Model(inputs=[text_input], outputs=output)

            self.model.compile(
                optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
            )

            # Callback MLflow pour suivre les métriques à chaque époque
            class MLflowMetricsLogger(keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    if logs is None:
                        return
                    # logs contient loss, accuracy, val_loss, val_accuracy, etc.
                    metrics = {}
                    for k, v in logs.items():
                        try:
                            metrics[k] = float(v)
                        except Exception:
                            continue
                    if metrics:
                        # Enregistre en tant que métriques de l'époque en cours
                        mlflow.log_metrics(metrics, step=epoch)

            lstm_callbacks = [
                ModelCheckpoint(
                    filepath="models/best_lstm_model.keras", save_best_only=True
                ),  # Enregistre le meilleur modèle
                EarlyStopping(
                    patience=3, restore_best_weights=True
                ),  # Arrête l'entraînement si la performance ne s'améliore pas
                TensorBoard(log_dir="logs"),  # Enregistre les journaux pour TensorBoard
                MLflowMetricsLogger(),
            ]

            history = self.model.fit(
                [train_padded_sequences],
                tf.keras.utils.to_categorical(y_train, num_classes=27),
                epochs=epochs,
                batch_size=batch_size,
                validation_data=(
                    [val_padded_sequences],
                    tf.keras.utils.to_categorical(y_val, num_classes=27),
                ),
                callbacks=lstm_callbacks,
            )

            # Logger les métriques finales (dernière époque)
            try:
                final_metrics = {}
                for key in ["loss", "accuracy", "val_loss", "val_accuracy"]:
                    vals = history.history.get(key)
                    if vals:
                        final_metrics[f"final_{key}"] = float(vals[-1])
                if final_metrics:
                    mlflow.log_metrics(final_metrics)
            except Exception:
                pass

            # Logger le modèle et les artifacts
            mlflow.keras.log_model(self.model, "lstm_model")
            mlflow.log_artifact("models/tokenizer_config.json")
            mlflow.log_artifact("models/best_lstm_model.keras")
            
            # Retourner l'historique pour le monitoring
            # Enregistrer l'expérience cumulée (date, commit, id, accuracy LSTM)
            lstm_acc = None
            try:
                vals = history.history.get("val_accuracy") or history.history.get("accuracy")
                if vals:
                    lstm_acc = float(vals[-1])
            except Exception:
                lstm_acc = None

            try:
                append_experience_entry(git_commit=git_commit, accuracy_lstm=lstm_acc, epochs=epochs, batch_size=batch_size)
            except Exception:
                logger.warning("Failed to write experience entry for LSTM run")

            return history

class ImageMobileNetV2Model:
    def __init__(self):
        self.model = None

    def preprocess_and_fit(self, X_train, y_train, X_val, y_val, epochs: int = 5, batch_size: int = 32):
        # Récupérer l'ID du commit git
        git_commit = get_git_commit(repo_path="/app")
        if git_commit == "unknown":
            logger.warning("Git commit not found for MobileNetV2 run (get_git_commit returned 'unknown')")
        
        # Paramètres
        num_classes = 27

        mlflow.set_experiment("rakuten_classification")
        with mlflow.start_run(run_name="mobilenetv2_training", log_system_metrics=True):
            mlflow.set_tag("git_commit", git_commit)
            # Tag epochs and batch_size for traceability
            try:
                mlflow.set_tag("epochs", str(epochs))
                mlflow.set_tag("batch_size", str(batch_size))
            except Exception:
                logger.debug("Failed to set epochs/batch_size tags for MobileNetV2")
           
            mlflow.log_params({
                "base_model": "MobileNetV2",
                "input_shape": (224, 224, 3),
                "num_classes": 27,
                "frozen_layers": "all",
                "trainable_layers": 0,
                "epochs": epochs,
                "batch_size": batch_size,
                "optimizer": "Adam",
                "learning_rate": 0.0005,
                "data_augmentation": True,
                "reduce_lr_on_plateau": True,
                "pooling": "GlobalAveragePooling2D",
            })

            # Créer les DataFrames avec noms de colonnes explicites
            y_train_renamed = y_train.astype(str).rename("prdtypecode")
            y_val_renamed = y_val.astype(str).rename("prdtypecode")
            df_train = pd.concat([X_train, y_train_renamed], axis=1)
            df_val = pd.concat([X_val, y_val_renamed], axis=1)

            # Créer un générateur d'images pour le set d'entraînement avec augmentation de données
            train_datagen = ImageDataGenerator(
                preprocessing_function=preprocess_input,  # Prétraitement MobileNetV2
                rotation_range=20,          # Rotation aléatoire jusqu'à 20°
                width_shift_range=0.2,      # Décalage horizontal de 20%
                height_shift_range=0.2,     # Décalage vertical de 20%
                horizontal_flip=True,       # Miroir horizontal aléatoire
                zoom_range=0.2,             # Zoom aléatoire de 20%
                shear_range=0.15,           # Cisaillement de 15%
                fill_mode='nearest'         # Remplissage des pixels après transformation
            )
            train_generator = train_datagen.flow_from_dataframe(
                dataframe=df_train,
                x_col="image_path",
                y_col="prdtypecode",
                target_size=(224, 224),  # Adapter à la taille d'entrée de MobileNetV2
                batch_size=batch_size,
                class_mode="categorical",  # Utilisez 'categorical' pour les entiers encodés en one-hot
                shuffle=True,
            )

            # Créer un générateur d'images pour le set de validation (sans augmentation, juste prétraitement)
            val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
            val_generator = val_datagen.flow_from_dataframe(
                dataframe=df_val,
                x_col="image_path",
                y_col="prdtypecode",
                target_size=(224, 224),
                batch_size=batch_size,
                class_mode="categorical",
                shuffle=False,  # Pas de mélange pour le set de validation
            )

    # Logger la correspondance des classes (indice -> label)
            try:
                mlflow.log_dict(train_generator.class_indices, "mobilenetv2_class_indices.json")
            except Exception:
                pass


            image_input = Input(
                shape=(224, 224, 3)
            )  # MobileNetV2 utilise également 224x224

            mobilenet_base = MobileNetV2(
                include_top=False, weights="imagenet", input_tensor=image_input
            )

            x = mobilenet_base.output
            # MobileNetV2 recommande GlobalAveragePooling2D au lieu de Flatten
            x = GlobalAveragePooling2D()(x)
            # Architecture améliorée avec plus de couches et Dropout
            x = Dense(512, activation="relu")(x)
            x = Dropout(0.5)(x)  # Dropout pour réduire l'overfitting
            x = Dense(256, activation="relu")(x)
            x = Dropout(0.3)(x)
            x = Dense(128, activation="relu")(x)
            x = Dropout(0.2)(x)
            output = Dense(num_classes, activation="softmax")(x)

            self.model = Model(inputs=mobilenet_base.input, outputs=output)

            # Transfer learning : geler toutes les couches MobileNetV2
            for layer in mobilenet_base.layers:
                layer.trainable = False

            # Optimiseur Adam avec learning rate adaptatif (ReduceLROnPlateau le réduira automatiquement)
            optimizer = Adam(learning_rate=0.0005)
            
            self.model.compile(
                optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"]
            )
            
            # Callback MLflow pour suivre les métriques à chaque époque
            class MLflowMetricsLogger(keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    if logs is None:
                        return
                    metrics = {}
                    for k, v in logs.items():
                        try:
                            metrics[k] = float(v)
                        except Exception:
                            continue
                    if metrics:
                        mlflow.log_metrics(metrics, step=epoch)


            mobilenet_callbacks = [
                ModelCheckpoint(
                    filepath="models/best_mobilenetv2_model.keras", save_best_only=True
                ),  # Enregistre le meilleur modèle
                EarlyStopping(
                    patience=5, restore_best_weights=True
                ),  # Arrête l'entraînement si la performance ne s'améliore pas
                ReduceLROnPlateau(
                    monitor='val_accuracy',
                    factor=0.5,
                    patience=2,
                    min_lr=1e-7,
                    verbose=1
                ),  # Réduit le learning rate quand la performance stagne
                TensorBoard(log_dir="logs"),  # Enregistre les journaux pour TensorBoard
                MLflowMetricsLogger(),
            ]

            history = self.model.fit(
                train_generator,
                epochs=epochs,
                validation_data=val_generator,
                callbacks=mobilenet_callbacks,
            )

            # Logger les métriques finales (dernière époque)
            try:
                final_metrics = {}
                for key in ["loss", "accuracy", "val_loss", "val_accuracy"]:
                    vals = history.history.get(key)
                    if vals:
                        final_metrics[f"final_{key}"] = float(vals[-1])
                if final_metrics:
                    mlflow.log_metrics(final_metrics)
            except Exception:
                pass

            # Évaluer et logger les métriques finales sur la validation
            try:
                eval_res = self.model.evaluate(val_generator, verbose=0)
                # eval_res correspond à [loss, accuracy] selon self.model.compile(...)
                if isinstance(eval_res, (list, tuple)) and len(eval_res) >= 2:
                    mlflow.log_metrics({
                        "final_val_loss": float(eval_res[0]),
                        "final_val_accuracy": float(eval_res[1])
                    })
            except Exception:
                pass

            # Logger le modèle et les artifacts spécifiques à MobileNetV2
            mlflow.keras.log_model(self.model, "mobilenetv2_model")
            mlflow.log_artifact("models/best_mobilenetv2_model.keras")
            
            # Retourner l'historique pour le monitoring
            # Enregistrer l'expérience cumulée (date, commit, id, accuracy conv)
            conv_acc = None
            try:
                vals = history.history.get("val_accuracy") or history.history.get("accuracy")
                if vals:
                    conv_acc = float(vals[-1])
            except Exception:
                conv_acc = None

            # si evaluate a donné une valeur, la prendre si disponible
            try:
                eval_res = locals().get("eval_res")
                if conv_acc is None and isinstance(eval_res, (list, tuple)) and len(eval_res) >= 2:
                    conv_acc = float(eval_res[1])
            except Exception:
                pass

            try:
                append_experience_entry(git_commit=git_commit, accuracy_conv=conv_acc, epochs=epochs, batch_size=batch_size)
            except Exception:
                logger.warning("Failed to write experience entry for MobileNetV2 run")

            return history


class concatenate:
    def __init__(self, tokenizer, lstm, mobilenetv2):
        self.tokenizer = tokenizer
        self.lstm = lstm
        self.mobilenetv2 = mobilenetv2

    def preprocess_image(self, image_path, target_size):
        img = load_img(image_path, target_size=target_size)
        img_array = img_to_array(img)
        img_array = preprocess_input(img_array)
        return img_array

    def predict(
        self, X_train, y_train, new_samples_per_class=50, max_sequence_length=10
    ):
        # Récupérer l'ID du commit git
        git_commit = get_git_commit(repo_path="/app")
        if git_commit == "unknown":
            logger.warning("Git commit not found for ensemble_prediction run (get_git_commit returned 'unknown')")
        
        
        mlflow.set_experiment("rakuten_classification")
        with mlflow.start_run(run_name="ensemble_prediction", log_system_metrics=True):
            mlflow.set_tag("git_commit", git_commit)
           
            # Logger les hyperparamètres
            mlflow.log_params({
                "new_samples_per_class": new_samples_per_class,
                "max_sequence_length": max_sequence_length,
                "num_classes": 27,
                "ensemble_method": "weighted_average"
            })

            num_classes = 27

            new_X_train = pd.DataFrame(columns=X_train.columns)
            new_y_train = pd.DataFrame(
                columns=[0]
            )  # Créez la structure pour les étiquettes

            # Boucle à travers chaque classe
            for class_label in range(num_classes):
                # Indices des échantillons appartenant à la classe actuelle
                indices = np.where(y_train == class_label)[0]

                # Sous-échantillonnage aléatoire pour sélectionner 'new_samples_per_class' échantillons
                sampled_indices = resample(
                    indices, n_samples=new_samples_per_class, replace=False, random_state=42
                )

                # Ajout des échantillons sous-échantillonnés et de leurs étiquettes aux DataFrames
                new_X_train = pd.concat([new_X_train, X_train.loc[sampled_indices]])
                new_y_train = pd.concat([new_y_train, y_train.loc[sampled_indices]])

            # Réinitialiser les index des DataFrames
            new_X_train = new_X_train.reset_index(drop=True)
            new_y_train = new_y_train.reset_index(drop=True)
            new_y_train = new_y_train.values.reshape(1350).astype("int")

            # Charger les modèles préalablement sauvegardés
            tokenizer = self.tokenizer
            lstm_model = self.lstm
            mobilenetv2_model = self.mobilenetv2

            train_sequences = tokenizer.texts_to_sequences(new_X_train["description"])
            train_padded_sequences = pad_sequences(
                train_sequences, maxlen=10, padding="post", truncating="post"
            )

            # Paramètres pour le prétraitement des images
            target_size = (
                224,
                224,
                3,
            )  # Taille cible pour le modèle MobileNetV2

            images_train = new_X_train["image_path"].apply(
                lambda x: self.preprocess_image(x, target_size)
            )

            images_train = tf.convert_to_tensor(images_train.tolist(), dtype=tf.float32)

            lstm_proba = lstm_model.predict([train_padded_sequences])

            mobilenetv2_proba = mobilenetv2_model.predict([images_train])

            # Logger des métriques sur les prédictions
            try:
                mlflow.log_metrics({
                    "lstm_prediction_samples": len(lstm_proba),
                    "mobilenetv2_prediction_samples": len(mobilenetv2_proba),
                    "total_samples_processed": len(new_X_train)
                })
            except Exception:
                pass

            return lstm_proba, mobilenetv2_proba, new_y_train

    def optimize(self, lstm_proba, mobilenetv2_proba, y_train, X_test=None, y_test=None):
        # NOTE :
        # L'appel à append_experience_entry doit être fait ici (et non dans predict()),
        # car c'est seulement après l'optimisation qu'on connaît les poids optimaux de l'ensemble
        # et qu'on peut calculer l'accuracy finale pertinente sur le jeu de test.
        # Appeler append_experience_entry dans predict() ne donnerait pas la vraie performance de l'ensemble optimisé.
        # Récupérer l'ID du commit git
        git_commit = get_git_commit(repo_path="/app")
        if git_commit == "unknown":
            logger.warning("Git commit not found for ensemble_optimization run (get_git_commit returned 'unknown')")
        with mlflow.start_run(run_name="ensemble_optimization", nested=True, log_system_metrics=True):
            mlflow.set_tag("git_commit", git_commit)
           
            # Logger les hyperparamètres d'optimisation
            mlflow.log_params({
                "optimization_method": "grid_search",
                "weight_steps": 101,
                "weight_range": "0.0-1.0"
            })
        
            # Recherche des poids optimaux en utilisant la validation croisée
            best_weights = None
            best_accuracy = 0.0

            for lstm_weight in np.linspace(0, 1, 101):  # Essayer différents poids pour LSTM
                mobilenetv2_weight = 1.0 - lstm_weight  # Le poids total doit être égal à 1

                combined_predictions = (lstm_weight * lstm_proba) + (
                    mobilenetv2_weight * mobilenetv2_proba
                )
                final_predictions = np.argmax(combined_predictions, axis=1)
                accuracy = accuracy_score(y_train, final_predictions)

                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_weights = (lstm_weight, mobilenetv2_weight)

            # Logger les résultats d'optimisation
            try:
                mlflow.log_metrics({
                    "best_ensemble_accuracy": best_accuracy,
                    "optimal_lstm_weight": best_weights[0] if best_weights else 0.0,
                    "optimal_mobilenetv2_weight": best_weights[1] if best_weights else 0.0
                })
                # Logger les poids optimaux comme artifact
                if best_weights:
                    weights_dict = {
                        "lstm_weight": float(best_weights[0]),
                        "mobilenetv2_weight": float(best_weights[1]),
                        "accuracy": float(best_accuracy)
                    }
                    mlflow.log_dict(weights_dict, "optimal_ensemble_weights.json")
            except Exception:
                pass    

            # Calculer l'accuracy finale sur X_test/y_test si fourni, sinon sur y_train
            final_accuracy = None
            if X_test is not None and y_test is not None:
                # Il faut générer les prédictions sur X_test avec les poids optimaux
                try:
                    # Prétraitement identique à la méthode predict
                    tokenizer = self.tokenizer
                    lstm_model = self.lstm
                    mobilenetv2_model = self.mobilenetv2

                    test_sequences = tokenizer.texts_to_sequences(X_test["description"])
                    test_padded_sequences = pad_sequences(
                        test_sequences, maxlen=10, padding="post", truncating="post"
                    )

                    target_size = (224, 224, 3)
                    images_test = X_test["image_path"].apply(
                        lambda x: self.preprocess_image(x, target_size)
                    )
                    images_test = tf.convert_to_tensor(images_test.tolist(), dtype=tf.float32)

                    lstm_proba_test = lstm_model.predict([test_padded_sequences])
                    mobilenetv2_proba_test = mobilenetv2_model.predict([images_test])

                    lw, mw = best_weights
                    combined_test_pred = (lw * lstm_proba_test) + (mw * mobilenetv2_proba_test)
                    final_pred = np.argmax(combined_test_pred, axis=1)
                    final_accuracy = accuracy_score(y_test, final_pred)
                except Exception as e:
                    logger.warning(f"Failed to compute final ensemble accuracy on test set: {e}")
                    final_accuracy = None
            else:
                # fallback: accuracy sur y_train (comme avant)
                final_accuracy = best_accuracy

            # Enregistrer l'expérience cumulée (date, commit, id, accuracy concatenation)
            try:
                append_experience_entry(git_commit=git_commit, accuracy_concat=final_accuracy)
            except Exception:
                logger.warning("Failed to write experience entry for ensemble optimization")

            return best_weights
