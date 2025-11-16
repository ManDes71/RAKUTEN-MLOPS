


# Template\_MLOps\_classification\_e-commerce

Pipeline MLOps pour classification e-commerce (texte + image) avec **Docker**, **DVC** et **TensorFlow/Keras**.

## 🧭 Vue d'ensemble

Pipeline MLOps complet avec Docker Compose, MLflow et support GPU pour la classification multimodale (texte + image) de produits e-commerce.

### Services disponibles

1. **MLflow Server** 
   - Tracking automatique des expériences
   - Accessible sur http://localhost:5000

2. **Preprocessing** 
   - Import des données depuis S3 (optionnel)
   - Copie `data/raw` → `data/preprocessed`
   - Extraction de features (texte NLTK + chemins images) → `artifacts/*.pkl`

3. **Training (CPU ou GPU)**
   - **LSTM** pour la classification de texte
   - **VGG16** pour la classification d'images
   - **Modèle combiné** multimodal
   - Tracking MLflow automatique des métriques et modèles

4. **Prediction**
   - Inférence sur les données de test
   - Génération de prédictions au format JSON

5. **API d'inférence FastAPI**
   - Endpoints pour texte seul, image seule, ou multimodal
   - Interface Swagger interactive sur http://localhost:8000/docs
   - Support des uploads d'images et saisie de texte

### Architecture du preprocessing

Le service `preprocess` est modulaire avec 3 étapes indépendantes :

| Étape | Commande | Description |
|-------|----------|-------------|
| **import** | `docker run ... preprocess import` | Télécharge les CSV depuis S3. Les images doivent être téléchargées manuellement depuis [Challengedata](https://challengedata.ens.fr/participants/challenges/35/) |
| **copy** | `docker run ... preprocess copy` | Copie `data/raw` → `data/preprocessed` pour séparer données brutes et traitées |
| **features** | `docker run ... preprocess features` | Tokenization NLTK du texte et extraction des features → `artifacts/*.pkl` |
| **all** | `docker run ... preprocess all` | Exécute les 3 étapes séquentiellement | 

---

## ⚡ Quick Start

```bash
# 1. Cloner le dépôt
git clone https://github.com/DataScientest-Studio/JUIL25-CMLOPS-RAKUTEN.git
cd JUIL25-CMLOPS-RAKUTEN

# 2. Corriger les permissions (si nécessaire)
sudo chown -R $(id -u):$(id -g) mlruns models artifacts logs

# 3. Voir les commandes disponibles
make help

# 4. Pipeline complet
make preprocess    # Preprocessing des données
make train         # Entraînement CPU (ou make train-gpu pour GPU)
make api           # Lancer l'API

# 5. Accéder aux interfaces
# - API: http://localhost:8000/docs
# - MLflow: http://localhost:5000
# - Grafana: http://localhost:3000 (User: Rakuten, Pass: Ml@ps)
```
surveiller l'entrainement :
docker logs ml-train-gpu --tail 50
---

## 📊 Monitoring avec Grafana

Le projet intègre un système de monitoring complet avec **Prometheus**, **Pushgateway** et **Grafana**.

### Dashboard Training Performance

Un dashboard Grafana est automatiquement provisionné pour suivre les performances d'entraînement :

**Métriques collectées :**
- 📈 Durée d'entraînement par modèle (LSTM, VGG16, Concatenate)
- 🎯 Accuracy et Loss (training et validation)
- 📊 Taille des datasets
- ⚙️ Nombre d'epochs complétées
- ✅ Statut de succès/échec des entraînements

**Pour accéder au monitoring :**

```bash
# 1. Lancer l'infrastructure de monitoring
docker-compose up -d mlflow prometheus pushgateway grafana node-exporter

# 2. Reconstruire l'image training (si nécessaire)
make build-train-gpu

# 3. Lancer un entraînement
make train-gpu

# 4. Accéder à Grafana
# URL: http://localhost:3000
# User: Rakuten
# Pass: Ml@ps

# 5. Le dashboard "ML Training Performance" est automatiquement disponible
```

**Interfaces de monitoring :**
- **Grafana** : http://localhost:3000 (dashboards de visualisation)
- **Prometheus** : http://localhost:9090 (métriques brutes)
- **Pushgateway** : http://localhost:9091 (métriques des jobs batch)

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

---

## 🚀 Utilisation avec Makefile (Recommandé)

Le projet dispose d'un **Makefile** qui simplifie l'exécution de tous les services. Voici les commandes principales :

### Commandes de base

```bash
# Afficher toutes les commandes disponibles
make help

# Construire toutes les images Docker
make build

# Lancer tous les services du pipeline (sauf API)
make up
```

### Pipeline ML complet

#### 1. Preprocessing des données
```bash
# Lancer le preprocessing (mode interactif - affiche les logs)
make preprocess

# Lancer en arrière-plan
make preprocess-bg
```

#### 2. Entraînement des modèles

**Version CPU (par défaut)**
```bash
# Entraînement interactif (vous voyez les epochs défiler)
make train

# Entraînement en arrière-plan
make train-bg

# Construire uniquement l'image d'entraînement CPU
make build-train
```

**Version GPU (si vous avez un GPU NVIDIA)**
```bash
# Entraînement GPU interactif (vous voyez les epochs et métriques en temps réel)
make train-gpu

# Entraînement GPU en arrière-plan
make train-gpu-bg

# Construire uniquement l'image d'entraînement GPU
make build-train-gpu
```

#### 3. Prédictions
```bash
# Lancer les prédictions (mode interactif)
make predict

# Lancer en arrière-plan
make predict-bg
```

#### 4. Tests
```bash
# Lancer les tests
make test

# Lancer en arrière-plan
make test-bg
```

### API d'inférence

```bash
# Lancer l'API (mode interactif)
make api

# Lancer l'API en arrière-plan
make api-bg

# L'API est accessible sur : http://localhost:8000/docs
```

### Commandes de gestion

```bash
# Arrêter tous les services
make down

# Voir les logs en temps réel
make logs

# Voir les logs d'un service spécifique
make logs-train
make logs-api
make logs-predict

# Voir le statut des conteneurs
make status

# Nettoyer complètement (conteneurs, volumes, images)
make clean
```

---

## 🐳 Utilisation directe avec Docker Compose

Si vous préférez utiliser directement `docker-compose`, voici les commandes équivalentes :

### Comprendre les profiles

Le projet utilise des **profiles Docker Compose** pour organiser les services :

- **Sans profile** (toujours actifs) : `mlflow`, `preprocess`, `test`
- **Profile `cpu`** : `train`, `predict`, `api` (versions CPU)
- **Profile `gpu`** : `traingpu` (version GPU avec support NVIDIA)

### Commandes Docker Compose

#### Lancer le preprocessing
```bash
docker-compose up --build preprocess
```

#### Lancer l'entraînement

**CPU :**
```bash
docker-compose --profile cpu up --build train
```

**GPU :**
```bash
docker-compose --profile gpu up --build traingpu
```

#### Lancer l'API
```bash
docker-compose --profile cpu up --build api

# En arrière-plan
docker-compose --profile cpu up -d --build api

# Accès : http://localhost:8000/docs
```

#### Lancer plusieurs services
```bash
# Tout le pipeline CPU
docker-compose --profile cpu up --build

# Tout le pipeline GPU
docker-compose --profile gpu up --build

# Les deux profils (CPU + GPU)
docker-compose --profile cpu --profile gpu up --build
```

#### Commandes de gestion
```bash
# Arrêter tous les services
docker-compose down

# Voir les logs
docker-compose logs -f

# Logs d'un service spécifique
docker-compose logs -f train
docker-compose logs -f api

# Statut des conteneurs
docker-compose ps
```

---

## 🔧 Résolution de problèmes

### Problème de permissions sur mlruns
Si vous rencontrez une erreur `PermissionError` avec le dossier `mlruns` :
```bash
sudo chown -R $(id -u):$(id -g) mlruns
```

### Problème de permissions générales
```bash
sudo chown -R $(id -u):$(id -g) mlruns models artifacts logs data
```

### Reconstruire une image spécifique
```bash
# Avec Makefile
make build-train-gpu

# Avec docker-compose
docker-compose --profile gpu build traingpu
```

### Nettoyer complètement Docker
```bash
# Avec Makefile
make clean
make prune

# Manuellement
docker-compose down -v --rmi local
docker system prune -f
```

---

## 📊 MLflow Tracking

Le serveur MLflow est automatiquement lancé et accessible sur : **http://localhost:5000**

Tous les entraînements (LSTM, VGG16, modèle combiné) sont automatiquement trackés avec :
- Métriques (loss, accuracy, val_loss, val_accuracy)
- Paramètres (epochs, batch_size, learning_rate, etc.)
- Modèles sauvegardés

---

## 🎯 Exemple de workflow complet

```bash
# 1. Vérifier que tout est prêt
make help

# 2. Preprocessing des données
make preprocess

# 3. Entraîner les modèles (CPU ou GPU selon votre config)
make train        # CPU
# ou
make train-gpu    # GPU

# 4. Lancer l'API d'inférence
make api

# 5. Tester l'API sur http://localhost:8000/docs
```

### Exemple de test avec l'API

Accédez à http://localhost:8000/docs et testez avec :

**Texte :**
```
Exacompta Boîte De 24 Onglets Alphabétiques À Fenêtre 36mm De Largeur Noir,Exacompta Boîte de 24 onglets alphabétiques à fenêtre
```

**Image :**
```
image_1005548636_product_*.jpg
```

---


## 📝 Architecture des services Docker

### Services et Profiles

| Service | Profile | Description | Port |
|---------|---------|-------------|------|
| `mlflow` | - (toujours actif) | Serveur de tracking MLflow | 5000 |
| `preprocess` | - (toujours actif) | Preprocessing des données | - |
| `test` | - (toujours actif) | Tests unitaires | - |
| `train` | `cpu` | Entraînement CPU (LSTM + VGG16) | - |
| `traingpu` | `gpu` | Entraînement GPU (LSTM + VGG16) | - |
| `predict` | `cpu` | Prédictions sur données de test | - |
| `api` | `cpu` | API FastAPI d'inférence | 8000 |

### Dépendances entre services

```
mlflow (démarrage)
  ↓
preprocess (se termine)
  ↓
train / traingpu (se termine)
  ↓
predict (se termine)
  ↓
test
```

---

## 🛠️ Configuration avancée

### Variables d'environnement

Les variables suivantes peuvent être configurées dans un fichier `.env` :

```bash
# Environnement
ENV=dev
LOG_LEVEL=INFO

# MLflow
MLFLOWTRACKING_URI=http://mlflow:5000
MLFLOW_EXPERIMENT_NAME=rakuten_classification

# GPU (pour le service traingpu)
NVIDIA_VISIBLE_DEVICES=all

# User/Group IDs (pour les permissions)
UID=1000
GID=1000
```

### Volumes partagés

Tous les services partagent les volumes suivants :
- `./data` → `/app/data` (données brutes et preprocessed)
- `./artifacts` → `/app/artifacts` (features extraites)
- `./models` → `/app/models` (modèles entraînés)
- `./logs` → `/app/logs` (logs TensorBoard)
- `./mlruns` → `/app/mlruns` (artifacts MLflow)

---

## 📚 Commandes utiles

### Makefile - Référence complète

```bash
# Aide
make help                    # Affiche toutes les commandes disponibles

# Construction
make build                   # Construit toutes les images
make build-preprocess        # Construit l'image preprocessing
make build-train             # Construit l'image training CPU
make build-train-gpu         # Construit l'image training GPU
make build-predict           # Construit l'image prediction
make build-api               # Construit l'image API

# Lancement global
make up                      # Lance tous les services (preprocess, train, predict, test) en mode CPU

# Exécution (mode interactif - avec logs)
make preprocess              # Lance preprocessing
make train                   # Lance training CPU
make train-gpu               # Lance training GPU
make predict                 # Lance prédictions
make test                    # Lance tests
make api                     # Lance API

# Exécution (mode arrière-plan)
make preprocess-bg           # Preprocessing en arrière-plan
make train-bg                # Training CPU en arrière-plan
make train-gpu-bg            # Training GPU en arrière-plan
make predict-bg              # Prédictions en arrière-plan
make test-bg                 # Tests en arrière-plan
make api-bg                  # API en arrière-plan

# Gestion
make up                      # Lance tous les services (preprocess, train, predict, test)
make down                    # Arrête tous les services
make restart                 # Redémarre tous les services (down + up)
make status                  # Affiche le statut des conteneurs
make logs                    # Affiche tous les logs
make logs-train              # Logs du training
make logs-api                # Logs de l'API
make clean                   # Nettoyage complet
make prune                   # Nettoyage des ressources Docker
```

---

docker compose restart node-exporter && sleep 5


