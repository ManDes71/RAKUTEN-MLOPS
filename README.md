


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
| **Prediction** | Inférence batch test | - | [Doc](#predictions) |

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

```bash
# 7. Monitoring complet
make monitoring              # Démarrer Prometheus + Grafana + Pushgateway

# 8. Accéder aux interfaces de monitoring
# - API Swagger: http://localhost:8000/docs
# - MLflow: http://localhost:5000
# - Grafana: http://localhost:3000 (admin/admin par défaut)
# - Prometheus: http://localhost:9090
```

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

make check-git-tag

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

### Exemple de test avec l'API

Accédez à http://localhost:8000/docs et testez avec :

**Texte :**
```
Exacompta Boîte De 24 Onglets Alphabétiques À Fenêtre 36mm De Largeur Noir,Exacompta Boîte de 24 onglets alphabétiques à fenêtre
```

**Image :**
```
image_1005548636_product_*.jpg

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

docker-compose build --no-cache train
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


ajoute une route POST /experiences/{id}/deploy qui renvoie la commande Git (ou déclenche un webhook) pour déployer le commit
