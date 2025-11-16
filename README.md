


# 🚀 Template MLOps - Classification E-Commerce Rakuten

Pipeline MLOps complet pour la classification multimodale (texte + image) de produits e-commerce avec **Docker**, **DVC**, **TensorFlow/Keras**, **MLflow**, **Prometheus** et **Grafana**.

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange.svg)](https://www.tensorflow.org/)
[![Docker](https://img.shields.io/badge/Docker-24+-blue.svg)](https://www.docker.com/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-green.svg)](https://mlflow.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table des matières

- [Vue d'ensemble](#-vue-densemble)
- [Quick Start](#-quick-start-5-minutes)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Monitoring & Notifications](#-monitoring--notifications)
- [API Training Queue](#-api-training-queue-avec-redis)
- [Troubleshooting](#-troubleshooting)
- [Documentation avancée](#-documentation-avancée)

---

## 🎯 Vue d'ensemble

Ce projet implémente un pipeline MLOps complet pour classifier des produits e-commerce en **27 catégories** en combinant :
- **Texte** (descriptions produits) → Modèle LSTM
- **Images** (photos produits) → Modèle MobileNetV2
- **Fusion** → Modèle concatené optimisé

### 🏗️ Services disponibles

| Service | Description | Port | Doc |
|---------|-------------|------|-----|
| **MLflow** | Tracking des expériences ML | 5000 | [Doc](#mlflow-tracking) |
| **API FastAPI** | Inférence REST + Training Queue | 8000 | [Swagger](http://localhost:8000/docs) |
| **Grafana** | Dashboards monitoring | 3000 | [Doc](#grafana-monitoring) |
| **Prometheus** | Collecte métriques | 9090 | - |
| **Redis** | File d'attente training | 6379 | [Doc](#api-training-queue-avec-redis) |
| **Preprocessing** | Pipeline ETL | - | [Doc](#preprocessing) |
| **Training** | Entraînement CPU/GPU | - | [Doc](#entraînement) |

---

## ⚡ Quick Start (5 minutes)

```bash
# 1. Cloner et entrer dans le projet
git clone https://github.com/DataScientest-Studio/JUIL25-CMLOPS-RAKUTEN.git
cd JUIL25-CMLOPS-RAKUTEN

# 2. Télécharger les données (images requises)
# Depuis : https://challengedata.ens.fr/participants/challenges/35/
# Placer dans : data/raw/image_train/ et data/raw/image_test/

# 3. Corriger les permissions
sudo chown -R $(id -u):$(id -g) mlruns models artifacts logs data

# 4. Pipeline ML complet
make preprocess          # Préparation des données
make train-gpu           # Entraînement (ou make train pour CPU)

# 5. Lancer l'API d'inférence
make api

# 6. Accéder aux interfaces
# - API Swagger: http://localhost:8000/docs
# - MLflow: http://localhost:5000
# - Grafana: http://localhost:3000 (admin/admin par défaut)
```

### 📊 Surveiller l'entraînement en temps réel

```bash
# Logs détaillés
docker logs -f ml-train-gpu

# Dashboard Grafana
open http://localhost:3000  # → "ML Training" dashboard
```

---

## 🏛️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Client / User                            │
└──────────────┬──────────────────────────┬───────────────────┘
               │                          │
               ▼                          ▼
    ┌──────────────────┐       ┌──────────────────┐
    │   FastAPI (8000) │       │  Grafana (3000)  │
    │   - Inférence    │       │   - Dashboards   │
    │   - /train/start │       │   - Alertes      │
    └────────┬─────────┘       └─────────┬────────┘
             │                           │
             ▼                           ▼
      ┌────────────┐            ┌──────────────────┐
      │   Redis    │            │   Prometheus     │
      │  (Queue)   │            │  (Métriques)     │
      └─────┬──────┘            └─────────┬────────┘
            │                             │
            ▼                             ▼
   ┌─────────────────┐          ┌──────────────────┐
   │ Training Worker │◄─────────┤  Pushgateway     │
   │  (Host Python)  │          │  (Export)        │
   └────────┬────────┘          └──────────────────┘
            │
            ▼
   ┌─────────────────────────────────────────┐
   │  Training Pipeline (Docker GPU)         │
   │  ┌─────────┐ ┌──────────┐ ┌──────────┐ │
   │  │  LSTM   │→│MobileNet │→│Concatena │ │
   │  │ (Texte) │ │ (Image)  │ │  (Fusion)│ │
   │  └─────────┘ └──────────┘ └──────────┘ │
   │         ↓            ↓            ↓      │
   │    ┌──────────────────────────────┐     │
   │    │      MLflow (Tracking)       │     │
   │    └──────────────────────────────┘     │
   └─────────────────────────────────────────┘
```

### 🔄 Flux de données

1. **Preprocessing** : `data/raw` → `data/preprocessed` → `artifacts/*.pkl`
2. **Training** : Artifacts → Modèles (LSTM, MobileNetV2, Concatenate) → `models/`
3. **Tracking** : Métriques → Pushgateway → Prometheus → Grafana
4. **Inférence** : API → Modèles → Prédictions JSON

---

## 📦 Installation

### Prérequis

- **Docker** ≥ 24.0
- **Docker Compose** ≥ 2.20
- **GPU NVIDIA** (optionnel, pour `make train-gpu`)
- **NVIDIA Container Toolkit** (si GPU)
- **Git** pour cloner le repo
- **Make** pour utiliser le Makefile

### Configuration GPU (optionnel)

```bash
# Installer NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker

# Vérifier
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

### Téléchargement des données

```bash
# 1. CSV (automatique via preprocessing)
make preprocess

# 2. Images (MANUEL - requis)
# Télécharger depuis : https://challengedata.ens.fr/participants/challenges/35/
# Alternative Kaggle : https://www.kaggle.com/datasets/parth70142/rakuten

# Placer dans :
# - data/raw/image_train/  (images d'entraînement)
# - data/raw/image_test/   (images de test)
```

---

## 📚 Utilisation

### 🎛️ Commandes Make (Recommandé)

```bash
# Voir toutes les commandes
make help

# ── Pipeline ML ──────────────────────────────────
make preprocess              # Preprocessing données
make train                   # Entraînement CPU
make train-gpu               # Entraînement GPU
make predict                 # Prédictions sur test
make api                     # Lancer API FastAPI

# ── Monitoring ──────────────────────────────────
make monitoring              # Prometheus + Grafana + Pushgateway
make worker                  # Worker queue Redis (training via API)
make full-stack              # Tout démarrer (monitoring + redis + api)

# ── Gestion ──────────────────────────────────────
make build                   # Construire toutes les images
make build-train-gpu         # Construire image training GPU
make up                      # Démarrer services
make down                    # Arrêter services
make logs                    # Voir logs
make status                  # Statut containers
make clean                   # Nettoyer tout
```

### 📋 Pipeline Complet Pas-à-Pas

```bash
# Étape 1 : Préparation des données
make preprocess              # ~2-5 min

# Étape 2 : Entraînement (GPU recommandé)
make train-gpu               # ~15-20 min
# Ou CPU (plus lent) :
make train                   # ~45-60 min

# Étape 3 : Monitoring (pendant l'entraînement)
# Ouvrir Grafana : http://localhost:3000
# Dashboard "ML Training" affiche :
#   - Progression (0-100%)
#   - État par modèle (LSTM, MobileNetV2, Concatenate)
#   - Accuracy en temps réel
#   - Durée d'entraînement

# Étape 4 : Prédictions
make predict                 # Génère predictions/predictions.json

# Étape 5 : API d'inférence
make api                     # API sur http://localhost:8000
# Tester sur : http://localhost:8000/docs
```

---

## 📊 Monitoring & Notifications

### Grafana Monitoring

Le dashboard **"ML Training"** affiche en temps réel :

| Panneau | Métriques | Utilité |
|---------|-----------|---------|
| **Progression** | 0-100% avec étapes | Voir où en est l'entraînement |
| **État Training** | LSTM, MobileNetV2, Concatenate | Quel modèle est actif |
| **Validation Accuracy** | Graphique temps réel | Performance des modèles |
| **Gauges Accuracy** | LSTM (67%), MobileNetV2 (44%), Concat (68%) | Résultats finaux |
| **Durée** | Secondes par modèle | Temps d'exécution |
| **Statut** | SUCCESS/FAILED | Détection erreurs |

**Accès Grafana :**
```bash
# Démarrer Grafana
make monitoring

# Accéder : http://localhost:3000
# Credentials : admin / admin (par défaut - changez dans .env avec GF_ADMIN_PASSWORD)
# Dashboard : "ML Training"
```

**Métriques Prometheus collectées :**
- `ml_training_progress_percent` : Progression 0-100%
- `ml_training_stage` : Étape actuelle (0=idle, 1=loading, 2=lstm, 3=mobilenetv2, 4=concatenate, 5=complete)
- `ml_training_in_progress` : Modèle en cours (0/1 par type)
- `ml_validation_final_accuracy` : Accuracy validation par modèle
- `ml_training_duration_seconds` : Durée par étape
- `ml_training_success` : Succès/échec (0/1)

### 📧 Notifications Email

Recevez des emails automatiques à chaque fin d'entraînement avec les métriques.

**Configuration rapide (Gmail) :**

```bash
# 1. Créer mot de passe d'application Gmail
# → https://myaccount.google.com/apppasswords
# → Créer "Rakuten ML" → Copier le mot de passe

# 2. Créer fichier .env
cp .env.example .env

# 3. Éditer .env
nano .env
```

**Contenu .env :**
```bash
# Email Gmail expéditeur
SMTP_SENDER=votre.email@gmail.com

# Destinataire(s) - plusieurs emails possibles
NOTIFICATION_EMAIL=alice@gmail.com,bob@outlook.com,charlie@company.fr

# Configuration Gmail
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587
SMTP_PASSWORD=abcdefghijklmnop  # Mot de passe d'application (16 caractères)
```

```bash
# 4. Redémarrer
docker-compose down && docker-compose up -d

# 5. Tester
make train-gpu
# → Email envoyé automatiquement à la fin
```

**Format email :**
```
🎉 Entraînement ML terminé

LSTM Accuracy: 67.4%
MobileNetV2 Accuracy: 42.9%
Concatenate Accuracy: 68.0%

Durée totale: 14.5 minutes
Status: ✅ COMPLETED
```

📖 **Documentation complète** : Voir [EMAIL_SETUP.md](EMAIL_SETUP.md) et [NOTIFICATIONS.md](NOTIFICATIONS.md)

---

## 🚀 API Training Queue (avec Redis)

Le système de training peut être déclenché via l'API REST, permettant :
- ✅ **File d'attente** : Multiples demandes sans conflit
- ✅ **Monitoring** : Statut en temps réel via API
- ✅ **Asynchrone** : Déclencher et surveiller sans bloquer
- ✅ **Non-intrusif** : `train.py` reste inchangé

### Architecture

```
Client ──POST /train/start──▶ FastAPI ──▶ Redis Queue
                                               │
                                               ▼
                                         Training Worker
                                         (Host Python)
                                               │
                                               ▼
                                        make train-gpu
                                         (train.py)
```

### Démarrage

```bash
# Terminal 1 : Démarrer l'infrastructure
make full-stack          # Redis + API + Monitoring

# Terminal 2 : Démarrer le worker
make worker              # Écoute la queue Redis
```

### Utilisation de l'API

**1. Déclencher un entraînement**
```bash
# Via curl
curl -X POST http://localhost:8000/train/start \
  -H "Content-Type: application/json" \
  -d '{"args": "all", "priority": 0}'

# Réponse
{
  "status": "queued",
  "message": "Entraînement ajouté à la queue (position 0)",
  "job": {
    "timestamp": "2025-11-16T18:30:00",
    "args": "all",
    "priority": 0
  }
}
```

**2. Consulter le statut**
```bash
curl http://localhost:8000/train/status

# Réponse (en cours)
{
  "status": "running",
  "timestamp": "2025-11-16T18:30:05",
  "metrics": {"message": "Training started"}
}

# Réponse (terminé)
{
  "status": "completed",
  "timestamp": "2025-11-16T18:45:23",
  "metrics": {
    "lstm_accuracy": 0.674,
    "mobilenetv2_accuracy": 0.429,
    "concatenate_accuracy": 0.680,
    "total_duration": 874.3
  }
}
```

**3. Voir la file d'attente**
```bash
curl http://localhost:8000/train/queue

{
  "queue_length": 2,
  "jobs": [
    {"timestamp": "...", "args": "all", "priority": 0},
    {"timestamp": "...", "args": "concatenate", "priority": 1}
  ]
}
```

### Interface Swagger

Accédez à **http://localhost:8000/docs** pour une interface interactive.

📖 **Documentation complète** : Voir [TRAINING_WORKER.md](TRAINING_WORKER.md)

---

## 🛠️ Troubleshooting

### ❌ Erreur : "Name or service not known"

**Symptôme :**
```
Failed to push metrics to Pushgateway
Failed to resolve 'api'
```

**Cause :** Services Pushgateway et API non démarrés.

**Solution :**
```bash
# Option 1 (automatique - RECOMMANDÉ)
make train-gpu              # Vérifie et démarre tout

# Option 2 (manuel)
make full-stack             # Démarre infrastructure
sleep 5
make train-gpu
```

### ❌ Container exited with code 1

**Causes possibles :**

1. **Infrastructure non démarrée**
```bash
# Vérifier
docker-compose ps | grep -E "(pushgateway|api)"

# Solution
make full-stack
```

2. **Permissions incorrectes**
```bash
sudo chown -R $(id -u):$(id -g) mlruns models artifacts logs data
```

3. **Données manquantes**
```bash
# Vérifier images
ls data/raw/image_train/ | wc -l     # Doit afficher > 0
ls data/raw/image_test/ | wc -l      # Doit afficher > 0
```

### ❌ GPU non détecté

```bash
# Vérifier NVIDIA
nvidia-smi

# Vérifier Docker GPU
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi

# Si erreur : Installer nvidia-container-toolkit
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

### ❌ Grafana - Dashboard vide

```bash
# Redémarrer Grafana
docker-compose restart grafana

# Vérifier Prometheus
curl http://localhost:9091/metrics | grep ml_training

# Forcer actualisation dashboard
# Grafana → ML Training → Settings → Refresh Dashboard
```

### ❌ Emails non reçus

```bash
# Vérifier configuration
cat .env | grep SMTP

# Tester connexion SMTP
docker logs ml-train-gpu | grep -i email

# Gmail : Vérifier mot de passe d'application
# → https://myaccount.google.com/apppasswords
```

### 📖 Guide complet

Voir [TROUBLESHOOTING.md](TROUBLESHOOTING.md) pour plus de solutions.

---

## 📁 Structure du projet

```
JUIL25-CMLOPS-RAKUTEN/
├── 📁 api/                          # API FastAPI
│   ├── main.py                      # Endpoints inférence + training queue
│   └── nomenclature.csv             # Mapping catégories
│
├── 📁 artifacts/                    # Features extraites (pkl)
│   ├── X_train.pkl, X_val.pkl       # Features preprocessed
│   ├── y_train.pkl, y_val.pkl       # Labels
│   └── training_status.json         # Statut temps réel
│
├── 📁 data/
│   ├── raw/                         # Données brutes (DVC)
│   │   ├── X_train_update.csv       # Descriptions + chemins images
│   │   ├── Y_train_CVw08PX.csv      # Labels
│   │   ├── image_train/             # ~84k images (MANUEL)
│   │   └── image_test/              # ~13k images (MANUEL)
│   └── preprocessed/                # Données copiées/traitées
│
├── 📁 docker/                       # Dockerfiles
│   ├── Dockerfile.api               # API FastAPI
│   ├── Dockerfile.train             # Training CPU
│   ├── Dockerfile.traingpu          # Training GPU
│   ├── Dockerfile.preprocessing     # ETL pipeline
│   └── Dockerfile.predict           # Inférence batch
│
├── 📁 grafana/                      # Configuration Grafana
│   └── provisioning/
│       └── dashboards/
│           └── ml-training.json     # Dashboard ML Training
│
├── 📁 logs/                         # Logs TensorBoard
│   ├── train/                       # Logs training
│   └── validation/                  # Logs validation
│
├── 📁 models/                       # Modèles entraînés
│   ├── best_lstm_model.h5           # LSTM (texte)
│   ├── best_mobilenetv2_model.h5    # MobileNetV2 (images)
│   ├── concatenate.h5               # Modèle fusionné
│   ├── best_weights.pkl             # Poids optimisés
│   ├── tokenizer_config.json        # Config tokenizer
│   └── mapper.json                  # Mapping catégories
│
├── 📁 mlruns/                       # Artifacts MLflow
│
├── 📁 pipelines/                    # Scripts pipeline
│   ├── preprocess.py                # ETL : import→copy→features
│   ├── train.py                     # Training : LSTM + MobileNetV2 + Concatenate
│   └── run_predict.py               # Prédictions batch
│
├── 📁 scripts/                      # Scripts utilitaires
│   ├── training_worker.py           # Worker Redis queue
│   ├── setup_nltk.py                # Download NLTK data
│   └── diagnostic.py                # Diagnostic modèles
│
├── 📁 src/                          # Code source
│   ├── data/                        # Import/copy données
│   ├── features/                    # Extraction features
│   ├── models/                      # Définitions modèles
│   │   ├── train_model.py           # TextLSTM, MobileNetV2, concatenate
│   │   └── model_loader.py          # Chargement modèles
│   ├── monitoring/
│   │   └── metrics.py               # Push métriques Prometheus
│   └── visualization/               # Plots et viz
│
├── 📄 docker-compose.yml            # Orchestration services
├── 📄 Makefile                      # Commandes simplifiées
├── 📄 requirements.*.txt            # Dépendances Python
├── 📄 .env.example                  # Template configuration
│
└── 📖 Documentation
    ├── README.md                    # Ce fichier
    ├── TRAINING_WORKER.md           # Doc API queue Redis
    ├── EMAIL_SETUP.md               # Config notifications email
    ├── NOTIFICATIONS.md             # Système notifications complet
    └── TROUBLESHOOTING.md           # Guide dépannage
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

## 📖 Documentation avancée

| Document | Description |
|----------|-------------|
| [TRAINING_WORKER.md](TRAINING_WORKER.md) | File d'attente Redis pour training via API |
| [EMAIL_SETUP.md](EMAIL_SETUP.md) | Configuration complète notifications email (Gmail, Outlook, etc.) |
| [NOTIFICATIONS.md](NOTIFICATIONS.md) | Système complet de notifications (Fichier, Email, Slack, Grafana) |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Guide de dépannage des erreurs courantes |
| [QUICK_START_EMAIL.md](QUICK_START_EMAIL.md) | Configuration email en 2 minutes |

---

## 🤝 Contributeurs & Support

**Projet développé par** : DataScientest - Promo JUIL25-CMLOPS

**Dépôt GitHub** : [DataScientest-Studio/JUIL25-CMLOPS-RAKUTEN](https://github.com/DataScientest-Studio/JUIL25-CMLOPS-RAKUTEN)

**Sources de données** :
- Challenge principal : [Challengedata ENS](https://challengedata.ens.fr/participants/challenges/35/)
- Alternative Kaggle : [Rakuten Dataset](https://www.kaggle.com/datasets/parth70142/rakuten)

**Pour signaler un bug ou demander une fonctionnalité** : Ouvrir une [Issue GitHub](https://github.com/DataScientest-Studio/JUIL25-CMLOPS-RAKUTEN/issues)

---

## 📜 License

Ce projet est sous licence MIT. Voir le fichier [LICENSE](LICENSE) pour plus de détails.

---

## 🎓 Ressources et références

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [TensorFlow Keras Guide](https://www.tensorflow.org/guide/keras)
- [Prometheus Documentation](https://prometheus.io/docs/)
- [Grafana Documentation](https://grafana.com/docs/)
- [Docker Compose Reference](https://docs.docker.com/compose/)
- [Redis Documentation](https://redis.io/docs/)

---

**Made with ❤️ by DataScientest Team - JUIL25-CMLOPS-RAKUTEN**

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


