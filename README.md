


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

## ▶️ Exécution : docker-train
---
#### version cpu

docker build -f docker/Dockerfile.train -t docker-train .

docker run  all -it --rm   -v "$PWD/artifacts:/app/artifacts"   -v "$PWD/models:/app/models"   -v "$PWD/data:/app/data"   -e MODELS_DIR="models"   -e ARTIFACTS_DIR="artifacts" docker-train


#### version gpu

docker build -f docker/Dockerfile.traingpu -t docker-train .

docker run --gpus all -it --rm   -v "$PWD/artifacts:/app/artifacts"   -v "$PWD/models:/app/models"   -v "$PWD/data:/app/data"   -e MODELS_DIR="models"   -e ARTIFACTS_DIR="artifacts" docker-train

---
## ▶️ Exécution : docker-predict

docker build -f docker/Dockerfile.predict -t docker-predict .

docker run -it --rm  -v $(pwd)/data:/app/data  docker-predict

---
---
## ▶️ Exécution : docker-api-inference
docker build -f docker/Dockerfile.api -t docker-api .

docker run --rm -p 8000:8000  -v "$PWD/models:/app/models"   -v "$PWD/artifacts:/app/artifacts"    docker-api


Parfait Manu — on va les lancer **à la carte**, sans tout démarrer. Voici le **mode d’emploi clair** avec ton `docker-compose.yml` actuel.

# Lancer un service précis

* **API seule (CPU)**

```bash
docker compose --profile cpu up -d api
```

> Accès : [http://localhost:\${API\_PORT:-8080}](http://localhost:${API_PORT:-8080})

* **Préprocessing seul**

```bash
docker compose up -d preprocessing
```

* **Train CPU seul**

```bash
docker compose --profile cpu up -d train
```

* **Train GPU seul**

```bash
docker compose --profile gpu up -d traingpu
```

* **Worker de prédiction seul**

```bash
docker compose --profile cpu up -d predict
```

# Éviter que Docker démarre les dépendances

Si tu veux **vraiment** ne lancer *que* le service demandé (même s’il a `depends_on`) :

```bash
docker compose up -d --no-deps api
```

# (Re)build ciblé avant de lancer

```bash
docker compose build api
docker compose up -d api
```

ou en one-shot :

```bash
docker compose up -d --build api
```

# Logs temps réel (service au choix)

```bash
docker compose logs -f api
```

# Stopper / supprimer un service (sans toucher aux autres)

```bash
docker compose stop api
docker compose rm -f api
```

# Lancer une exécution “one-shot” (job qui s’arrête)

Ex. relancer un script de prétraitement sans garder le conteneur :

```bash
docker compose run --rm preprocessing python -m src.preprocessing.run
```

# Mettre à l’échelle un service (ex. plusieurs workers predict)

```bash
docker compose up -d --scale predict=3 predict
```

# Ports et profils (rappel utile)

* Conflit avec 8000 ? Change simplement l’expo côté host via `.env` :

  ```
  API_PORT=8080
  ```

  et relance :

  ```bash
  docker compose --profile cpu up -d api
  ```
* GPU : n’oublie `--profile gpu` (et NVIDIA configuré).

---

Si tu veux, je te fournis un **Makefile** “prêt à l’emploi” avec des cibles `make api`, `make train`, `make gpu-train`, `make predict`, `make logs-api`, etc., pour automatiser ces commandes.
