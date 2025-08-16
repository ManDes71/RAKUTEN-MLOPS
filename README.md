

# Template\_MLOps\_classification\_e-commerce

Pipeline MLOps pour classification e-commerce (texte + image) avec **Docker**, **DVC** et **TensorFlow/Keras**.

## 🧭 Vue d’ensemble

* **docker-preprocessing** :

  1. import (S3 → `data/raw`) *(optionnel, skippable)*
  2. copy (`data/raw` → `data/preprocessed`)
  3. features (texte + chemins images) → `artifacts/*.pkl`
* **docker-modelisation** *(à venir)* : entraînement LSTM (texte) + VGG16 (image) + modèle de combinaison.
* **docker-prediction** *(à venir)* : inférence sur nouveaux échantillons.

> Le pipeline est robuste aux cas sans images (ex : images gérées par DVC côté hôte). Les étapes image sont alors “skippées”.

---

## 📦 Prérequis

* Docker ≥ 24
* (Optionnel) WSL2 (Ubuntu) si tu es sous Windows
* DVC ≥ 3.6x (remote configuré, ex : `gdrive`)
* Python 3.10 sur l’hôte **non requis** (tout s’exécute dans Docker)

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

## 🧰 Build de l’image preprocessing

**Variante  : NLTK “baked”** (plus de download au runtime)

`docker/Dockerfile.preprocessing` inclut :

```dockerfile
ENV NLTK_DATA=/usr/local/share/nltk_data
RUN python -m nltk.downloader -d "$NLTK_DATA" punkt stopwords wordnet
```

Build :

```bash
docker build --no-cache \
  -f docker/Dockerfile.preprocessing \
  -t docker-preprocessing .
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


> **Montages de volumes** recommandés : `data/`, `artifacts/`, `models/` (si le code écrit `models/mapper.pkl`), et (si non-baked) `nltk_data/`.

tu as raison — j’ai zappé l’étape 1 🙈. voici le bloc à ajouter dans le README (section “Exécution”) pour **documenter l’étape 1 : import**.

---

### Étape 1 — **import** (S3 → `data/raw`)

**But :** télécharger les **CSV** bruts (et créer la structure d’images) dans `RAW_DIR` sans toucher `PREPROC_DIR`.

* **Entrées :**

  * `BUCKET_URL` (par défaut : S3 public du projet)
  * `RAW_DIR` (par défaut `data/raw`)

* **Sorties :**

  * `RAW_DIR/X_train_update.csv`
  * `RAW_DIR/X_test_update.csv`
  * `RAW_DIR/Y_train_CVw08PX.csv`
  * `RAW_DIR/image_train/` et `RAW_DIR/image_test/` (dossiers créés ; **images non téléchargées** si `SKIP_IMAGES=1`, recommandé car gérées par DVC)

* **Comportement :**

  * Si un fichier existe déjà, `ASSUME_YES=1` permet d’écraser sans prompt (sinon l’étape peut demander une saisie).
  * **Ne supprime pas** `PREPROC_DIR`.
  * Utilise `BUCKET_URL` pour les CSV ; pour les images, on déconseille le téléchargement direct (privilégier DVC).

**Commandes :**

```bash
# Étape 1 seule
docker run --rm -u $(id -u):$(id -g) \
  -v "$PWD/data:/app/data" \
  -e ASSUME_YES=1 \
  -e SKIP_IMAGES=1 \        # évite de tenter lister/télécharger les images
  -e RAW_DIR="data/raw" \
  -e BUCKET_URL="https://mlops-project-db.s3.eu-west-1.amazonaws.com/classification_e-commerce/" \
  docker-preprocessing import
```

> 💡 Si tu ne veux **pas** (re)télécharger et préfères tes données locales/DVC, **ne lance pas `import`** : enchaîne directement **`copy`** puis **`features`**. Pour tester sans toucher `data/raw` (suivi par DVC), utilise un autre dossier : `-e RAW_DIR="data/raw2"` avec `import` ou `copy`.

---

si tu veux, je te renvoie le README complet avec ce bloc intégré au bon endroit.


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
* Si le code écrit dans `models/` (ex: `models/mapper.pkl`) et que tu ne l’as pas déplacé vers `artifacts/`, **monte `models/`** :

  ```bash
  -v "$PWD/models:/app/models"
  ```

---

## 📝 Git & DVC — **Choix A** (dvc add sur les outputs)

Après `copy` puis `features` :

1. **Propriété** (si tu as lancé en root par erreur)

   ```bash
   sudo chown -R "$USER":"$USER" data/preprocessed artifacts models
   ```

2. **Suivre avec DVC**

   ```bash
   dvc add data/preprocessed/image_train data/preprocessed/image_test \
           artifacts/X_train.pkl artifacts/X_val.pkl artifacts/y_train.pkl artifacts/y_val.pkl
   # si le tokenizer est sous artifacts/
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

## ⚠️ Pièges fréquents & solutions

* **`EOFError: input()`** : passe `-e ASSUME_YES=1` pour rendre les checks non interactifs.
* **403 S3 sur `image_train/`** : c’est normal si listing interdit → `-e SKIP_IMAGES=1` (et utilise DVC pour les images).
* **`PermissionError: models/mapper.pkl`** : monte `-v "$PWD/models:/app/models"` **ou** modifie le code pour écrire le mapper dans `ARTIFACTS_DIR`.
* **`PREPROC_DIR` supprimé avant `features`** : le nettoyage doit se faire **uniquement** dans l’étape `copy`. (Le `preprocess.py` fourni gère ça.)
* **NLTK `Permission denied: /nltk_data`** : soit NLTK baked dans l’image, soit monte un volume et exporte `NLTK_DATA=/app/nltk_data`.

---

## 🔮 Roadmap

* **docker-modelisation** : entraînement LSTM + VGG16 + concat (poids optimaux) → `models/*.h5`, `models/concatenate.h5`, `models/best_weights.pkl`.
* **docker-prediction** : API batch/REST d’inférence.

---
