


# Template\_MLOps\_classification\_e-commerce

Pipeline MLOps pour classification e-commerce (texte + image) avec **Docker**, **DVC** et **TensorFlow/Keras**.

## 🧭 Vue d’ensemble

* **docker-preprocessing** :

  1. import (S3 → `data/raw`) *(optionnel, skippable)*
  2. copy (`data/raw` → `data/preprocessed`)
  3. features (texte + chemins images) → `artifacts/*.pkl`
* **docker-modelisation** *(à venir)* : entraînement LSTM (texte) + VGG16 (image) + modèle de combinaison.
* **docker-prediction** *(à venir)* : inférence sur nouveaux échantillons.

> Le docker-preprocessing est  constitué de 3 parties pouvant être appelées indépendemment.
* une première partie pour l'importation des données. Celle-ci concerne uniquement les fichiers au format CSV. Les images sont à télécharger directement depuis le site Challengedata.
* la partie "copy" permet de différencier un stockage des images brutes des images préprocessées (`data/raw` → `data/preprocessed`)
* la partie "features" prépare les données (initialement des dataframes au format csv de descriptions de produits) et créé des fichiers (-> artifacts/*.pkl ) issus de la tranformation des descriptions par NLTK en tokens de mots. 

---

## 📦 Prérequis

* Docker ≥ 24
* (Optionnel) WSL2 (Ubuntu) si tu es sous Windows
* DVC ≥ 3.6x (remote configuré, ex : `gdrive`)
* Python 3.10 sur l’hôte **non requis** (tout s’exécute dans Docker)
* Les images sont à télécharger directement depuis https://challengedata.ens.fr/participants/challenges/35/, vous devez les déposer dans les  dossiers image_train et image_test en respectant la structute suivante (dossier data/raw)
Localisation alternative des sources : https://www.kaggle.com/datasets/parth70142/rakuten
Adresse du présent dépôt : https://github.com/DataScientest-Studio/JUIL25-CMLOPS-RAKUTEN
---

## 🗂️ Arborescence (hôte)

```
repo/
├─ src/
│  ├─ data/                  # import/copy
│  └─ features/              # preprocessing texte & images
├─ pipelines/
│  └─ preprocess.py          # CLI: all | copy | features
├─ docker/
│  └─ Dockerfile.preprocessing
├─ data/
│  ├─ raw/                   # CSV + images (gérés par DVC)
│  └─ preprocessed/          # (généré)
├─ artifacts/                # X_train.pkl, y_train.pkl, ...
├─ models/                   # (monté ou non selon config)
├─ nltk_data/                # (option volume si non-baked)
├─ .dvc/                     # cache & config DVC
├─ .gitignore
└─ .dockerignore
```


---

## ▶️ Exécution : docker-preprocessing

L’ENTRYPOINT accepte : `all | import | copy | features | 2 | 3`.

### Variables d’environnement (avec valeurs par défaut dans l’image)

* `RAW_DIR="data/raw"`
* `PREPROC_DIR="data/preprocessed"`
* `ARTIFACTS_DIR="artifacts"`
* `BUCKET_URL="https://mlops-project-db.s3.eu-west-1.amazonaws.com/classification_e-commerce/"`
* (optionnels) `ASSUME_YES=1` *(évite les input())*, `SKIP_IMAGES=1` *(ne tente pas de lister/télécharger `image_train/` depuis S3)*




---

### Étape 1 — **import** (S3 → `data/raw`)

**But :** télécharger les **CSV** bruts (et créer la structure d’images) dans `RAW_DIR` .

* **Entrées :**

  * `BUCKET_URL` (par défaut : S3 public du projet)
  * `RAW_DIR` (par défaut `data/raw`)

* **Sorties :**

  * `RAW_DIR/X_train_update.csv`
  * `RAW_DIR/X_test_update.csv`
  * `RAW_DIR/Y_train_CVw08PX.csv`
  * `RAW_DIR/image_train/` et `RAW_DIR/image_test/` (dossiers créés ; **images non téléchargées** si `SKIP_IMAGES=1`, recommandé car gérées par DVC)

* **Comportement :**

  
  * Utilise `BUCKET_URL` pour les CSV ; pour les images, on déconseille le téléchargement direct (privilégier DVC).

**Commandes :**

```bash
# Étape 1 seule
docker run --rm -u $(id -u):$(id -g) \
  -v "$PWD/data:/app/data" \
  -e ASSUME_YES=1 \         # évite les inputs des programmes
  -e SKIP_IMAGES=1 \        # évite de tenter lister/télécharger les images
  -e RAW_DIR="data/raw" \
  -e BUCKET_URL="https://mlops-project-db.s3.eu-west-1.amazonaws.com/classification_e-commerce/" \
  docker-preprocessing import
```

> 💡Pour ne pas (re)télécharger et travailler sur les données locales/DVC, **ne pas lancer** avec le paramêtre **`import`**  mais plutôt enchaîner directement avec **`copy`** puis **`features`**. Pour tester sans toucher `data/raw` (suivi par DVC), on peut utiliser un autre dossier : `-e RAW_DIR="data/raw2"` avec `import` ou `copy`.

---



### Étape 2 — **copy** (`data/raw` → `data/preprocessed`)

```bash
rm -rf data/preprocessed
docker run --rm -u $(id -u):$(id -g) \
  -v "$PWD/data:/app/data" \
  -v "$PWD/artifacts:/app/artifacts" \
  -v "$PWD/models:/app/models" \
  -e ASSUME_YES=1 -e SKIP_IMAGES=1 \
  -e RAW_DIR="data/raw" -e PREPROC_DIR="data/preprocessed" \
  -e ARTIFACTS_DIR="artifacts" \
  docker-preprocessing copy
```

### Étape 3 — **features** → `artifacts/*.pkl`

```bash
docker run --rm -u $(id -u):$(id -g) \
  -v "$PWD/data:/app/data" \
  -v "$PWD/artifacts:/app/artifacts" \
  -v "$PWD/models:/app/models" \
  -e ASSUME_YES=1 -e SKIP_IMAGES=1 \
  -e RAW_DIR="data/raw" -e PREPROC_DIR="data/preprocessed" \
  -e ARTIFACTS_DIR="artifacts" \
  docker-preprocessing features
```

### Tout faire — **all** (import → copy → features)

```bash
docker run --rm -u $(id -u):$(id -g) \
  -v "$PWD/data:/app/data" \
  -v "$PWD/artifacts:/app/artifacts" \
  -v "$PWD/models:/app/models" \
  -e ASSUME_YES=1 -e SKIP_IMAGES=1 \
  docker-preprocessing
```

> **Astuce test** : utiliser un autre dossier brut sans toucher `data/raw` (DVC)
> `-e RAW_DIR="data/raw2"`

---

## 🔐 Permissions & utilisateurs

* Lancer le conteneur avec **ton UID/GID** :

  ```bash
  -u $(id -u):$(id -g)
  ```
Sans cette options vous risquez d'avoir des problèmes de droits pour les dossiers et fichiers créés par le Docker.

---

## 📝 Git & DVC — **Choix A** (dvc add sur les outputs)

Après `copy` puis `features` :

Il faut enregistrer les données dans DVC !

1. **Propriété** (si tu avous avez lancé en root par erreur => sans -u $(id -u):$(id -g) )

   ```bash
   sudo chown -R "$USER":"$USER" data/preprocessed artifacts models
   ```

2. **Suivre avec DVC**

   ```bash
   dvc add data/preprocessed/image_train data/preprocessed/image_test \
           artifacts/X_train.pkl artifacts/X_val.pkl artifacts/y_train.pkl artifacts/y_val.pkl
  
   # dvc add artifacts/tokenizer_config.json
   ```



6. **Commit & push**

   ```bash
   git add .gitignore .dockerignore data/preprocessed/*.dvc artifacts/*.dvc 
   git commit -m "Track preprocessed & artifacts with DVC; keep dirs visible"
   git push
   dvc push 
   ```




---

## 🔮 Roadmap

* **docker-modelisation** : entraînement LSTM + VGG16 + concat (poids optimaux) → `models/*.h5`, `models/concatenate.h5`, `models/best_weights.pkl`.
* **docker-prediction** : API batch/REST d’inférence.

---
