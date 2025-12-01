# 🚀 Guide de déploiement des DAGs Airflow sur EC2

## 📋 Table des matières

1. [Prérequis](#prérequis)
2. [Configuration de l'instance EC2](#configuration-de-linstance-ec2)
3. [Installation d'Airflow](#installation-dairflow)
4. [Configuration du projet](#configuration-du-projet)
5. [Déploiement des DAGs](#déploiement-des-dags)
6. [Configuration des services](#configuration-des-services)
7. [Tests et validation](#tests-et-validation)
8. [Monitoring et maintenance](#monitoring-et-maintenance)
9. [Troubleshooting](#troubleshooting)

---

## 🎯 Prérequis

### Instance EC2

- **Type** : t3.medium minimum (2 vCPU, 4 GB RAM)
- **OS** : Ubuntu 22.04 LTS
- **Stockage** : 30 GB minimum
- **Security Group** :
  - Port 22 (SSH)
  - Port 8080 (Airflow UI)
  - Port 5000 (MLflow - optionnel)

### Accès et credentials

- ✅ Clé SSH pour accéder à l'EC2
- ✅ Credentials AWS (Access Key + Secret Key) ou IAM Role
- ✅ Accès au bucket S3 : `mlops-dvc-s3store`
- ✅ Accès au repository Git

---

## 🖥️ Configuration de l'instance EC2

### 1. Connexion à l'instance

```bash
# Depuis votre machine locale
ssh -i /path/to/your-key.pem ubuntu@<EC2_PUBLIC_IP>
```

### 2. Mise à jour du système

```bash
# Mettre à jour les packages
sudo apt-get update
sudo apt-get upgrade -y

# Installer les outils de base
sudo apt-get install -y \
    git \
    make \
    build-essential \
    python3-pip \
    python3-venv \
    docker.io \
    docker-compose
```

### 3. Configuration Docker

```bash
# Ajouter l'utilisateur au groupe docker
sudo usermod -aG docker ubuntu

# Démarrer Docker
sudo systemctl start docker
sudo systemctl enable docker

# Vérifier l'installation
docker --version
docker-compose --version
```

> ⚠️ **Important** : Déconnectez-vous et reconnectez-vous pour que les changements de groupe prennent effet.

---

## 📦 Installation d'Airflow

### 1. Créer un environnement virtuel

```bash
# Créer un environnement virtuel pour Airflow
python3 -m venv ~/airflow-venv

# Activer l'environnement
source ~/airflow-venv/bin/activate

# Mettre à jour pip
pip install --upgrade pip
```

### 2. Installer Airflow et ses dépendances

```bash
# Définir la version d'Airflow
export AIRFLOW_VERSION=2.7.0
export PYTHON_VERSION="$(python3 --version | cut -d " " -f 2 | cut -d "." -f 1-2)"
export CONSTRAINT_URL="https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt"

# Installer Airflow
pip install "apache-airflow==${AIRFLOW_VERSION}" --constraint "${CONSTRAINT_URL}"

# Installer les providers nécessaires
pip install apache-airflow-providers-docker
pip install boto3 pandas mlflow
```

### 3. Initialiser Airflow

```bash
# Définir le répertoire Airflow
export AIRFLOW_HOME=~/airflow

# Initialiser la base de données
airflow db init

# Créer un utilisateur admin
airflow users create \
    --username admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@example.com \
    --password admin
```

> 💡 **Conseil** : Changez le mot de passe par défaut en production !

---

## 🔧 Configuration du projet

### 1. Cloner le repository

```bash
# Se placer dans le répertoire home
cd /home/ubuntu

# Cloner le projet
git clone https://github.com/DataScientest-Studio/JUIL25-CMLOPS-RAKUTEN.git

# Vérifier le clone
cd JUIL25-CMLOPS-RAKUTEN
ls -la
```

### 2. Configurer les variables d'environnement

```bash
# Éditer le fichier .bashrc
nano ~/.bashrc

# Ajouter à la fin du fichier :
export AIRFLOW_HOME=~/airflow
export AIRFLOW_PROJECT_DIR=/home/ubuntu/JUIL25-CMLOPS-RAKUTEN
export MLFLOW_TRACKING_URI=http://localhost:5000
export AWS_DEFAULT_REGION=eu-north-1

# Sauvegarder (Ctrl+O, Enter, Ctrl+X)

# Recharger le fichier
source ~/.bashrc

# Vérifier les variables
echo $AIRFLOW_PROJECT_DIR
```

### 3. Configurer les credentials AWS

**Option A : IAM Role (RECOMMANDÉ)**

```bash
# Attacher un IAM Role à l'instance EC2 avec les permissions :
# - s3:GetObject
# - s3:PutObject
# - s3:ListBucket
# sur le bucket mlops-dvc-s3store

# Aucune configuration supplémentaire nécessaire
```

**Option B : Credentials manuels**

```bash
# Configurer AWS CLI
aws configure

# Entrer :
# AWS Access Key ID: <votre_access_key>
# AWS Secret Access Key: <votre_secret_key>
# Default region name: eu-north-1
# Default output format: json
```

**Option C : Via Airflow Connections**

```bash
# Créer une connexion AWS dans Airflow UI
# Admin > Connections > Add a new record
# - Connection Id: aws_default
# - Connection Type: Amazon Web Services
# - AWS Access Key ID: <votre_access_key>
# - AWS Secret Access Key: <votre_secret_key>
# - Extra: {"region_name": "eu-north-1"}
```

### 4. Construire les images Docker

```bash
cd /home/ubuntu/JUIL25-CMLOPS-RAKUTEN

# Construire l'image de prédiction
make build-predict

# Construire l'image de drift monitoring
make build-drift-monitor

# Vérifier les images
docker images | grep -E "docker-predict|docker-drift"
```

---

## 📊 Déploiement des DAGs

### 1. Copier les DAGs dans Airflow

```bash
# Créer le répertoire des DAGs s'il n'existe pas
mkdir -p ~/airflow/dags

# Copier les DAGs de production
cp /home/ubuntu/JUIL25-CMLOPS-RAKUTEN/dags/dag_prediction.py ~/airflow/dags/
cp /home/ubuntu/JUIL25-CMLOPS-RAKUTEN/dags/dag_retraining.py ~/airflow/dags/

# Vérifier la copie
ls -lh ~/airflow/dags/
```

### 2. Vérifier la syntaxe des DAGs

```bash
# Activer l'environnement virtuel si nécessaire
source ~/airflow-venv/bin/activate

# Vérifier la syntaxe Python
python3 -m py_compile ~/airflow/dags/dag_prediction.py
python3 -m py_compile ~/airflow/dags/dag_retraining.py

# Lister les DAGs détectés par Airflow
airflow dags list

# Vérifier les erreurs d'import
airflow dags list-import-errors
```

**Résultat attendu** :
```
dag_id            | filepath          | owner | paused
==================+===================+=======+=======
prediction_weekly | dag_prediction.py | fdemi | True
retraining        | dag_retraining.py | fdemi | True
```

---

## ⚙️ Configuration des services

### 1. Démarrer MLflow (optionnel mais recommandé)

```bash
cd /home/ubuntu/JUIL25-CMLOPS-RAKUTEN

# Démarrer MLflow avec Docker Compose
docker-compose up -d mlflow

# Vérifier que MLflow est accessible
curl http://localhost:5000/health
```

### 2. Configurer Airflow comme service systemd

**Créer le service Airflow Webserver**

```bash
sudo tee /etc/systemd/system/airflow-webserver.service > /dev/null << 'EOF'
[Unit]
Description=Airflow webserver
After=network.target

[Service]
Type=simple
User=ubuntu
Group=ubuntu
Environment="PATH=/home/ubuntu/airflow-venv/bin:/usr/local/bin:/usr/bin:/bin"
Environment="AIRFLOW_HOME=/home/ubuntu/airflow"
Environment="AIRFLOW_PROJECT_DIR=/home/ubuntu/JUIL25-CMLOPS-RAKUTEN"
Environment="MLFLOW_TRACKING_URI=http://localhost:5000"
Environment="AWS_DEFAULT_REGION=eu-north-1"
WorkingDirectory=/home/ubuntu
ExecStart=/home/ubuntu/airflow-venv/bin/airflow webserver -p 8080
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
```

**Créer le service Airflow Scheduler**

```bash
sudo tee /etc/systemd/system/airflow-scheduler.service > /dev/null << 'EOF'
[Unit]
Description=Airflow scheduler
After=network.target

[Service]
Type=simple
User=ubuntu
Group=ubuntu
Environment="PATH=/home/ubuntu/airflow-venv/bin:/usr/local/bin:/usr/bin:/bin"
Environment="AIRFLOW_HOME=/home/ubuntu/airflow"
Environment="AIRFLOW_PROJECT_DIR=/home/ubuntu/JUIL25-CMLOPS-RAKUTEN"
Environment="MLFLOW_TRACKING_URI=http://localhost:5000"
Environment="AWS_DEFAULT_REGION=eu-north-1"
WorkingDirectory=/home/ubuntu
ExecStart=/home/ubuntu/airflow-venv/bin/airflow scheduler
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
```

**Activer et démarrer les services**

```bash
# Recharger systemd
sudo systemctl daemon-reload

# Activer les services au démarrage
sudo systemctl enable airflow-webserver
sudo systemctl enable airflow-scheduler

# Démarrer les services
sudo systemctl start airflow-webserver
sudo systemctl start airflow-scheduler

# Vérifier le statut
sudo systemctl status airflow-webserver
sudo systemctl status airflow-scheduler
```

### 3. Vérifier l'accès à l'interface Airflow

```bash
# Depuis l'EC2
curl http://localhost:8080

# Depuis votre navigateur
# http://<EC2_PUBLIC_IP>:8080
# Username: admin
# Password: admin
```

---

## 🧪 Tests et validation

### 1. Tester le DAG 1 (prediction_weekly)

```bash
# Activer l'environnement virtuel
source ~/airflow-venv/bin/activate

# Tester le DAG complet
airflow dags test prediction_weekly 2025-01-01

# Tester une tâche spécifique
airflow tasks test prediction_weekly download_from_s3 2025-01-01
```

**Vérifier les logs** :
```bash
# Logs de la tâche
cat ~/airflow/logs/dag_id=prediction_weekly/run_id=*/task_id=download_from_s3/attempt=*.log
```

### 2. Tester le DAG 2 (retraining)

```bash
# Tester le DAG complet
airflow dags test retraining 2025-01-01

# Tester une tâche spécifique
airflow tasks test retraining download_data 2025-01-01
```

### 3. Activer les DAGs

**Via CLI** :
```bash
# Activer le DAG 1
airflow dags unpause prediction_weekly

# Activer le DAG 2
airflow dags unpause retraining

# Vérifier l'état
airflow dags list
```

**Via l'interface web** :
1. Ouvrir http://<EC2_PUBLIC_IP>:8080
2. Cliquer sur le toggle à gauche du nom du DAG
3. Le DAG passe de "Paused" à "Active"

### 4. Déclencher manuellement un DAG

**Via CLI** :
```bash
# Déclencher le DAG 1
airflow dags trigger prediction_weekly

# Voir l'état du run
airflow dags list-runs -d prediction_weekly
```

**Via l'interface web** :
1. Cliquer sur le DAG
2. Cliquer sur le bouton "Trigger DAG" (▶️)
3. Confirmer

---

## 📊 Monitoring et maintenance

### 1. Surveiller les logs

```bash
# Logs du webserver
sudo journalctl -u airflow-webserver -f

# Logs du scheduler
sudo journalctl -u airflow-scheduler -f

# Logs d'un DAG spécifique
tail -f ~/airflow/logs/dag_id=prediction_weekly/run_id=*/task_id=*/attempt=*.log
```

### 2. Vérifier l'état des services

```bash
# État des services Airflow
sudo systemctl status airflow-webserver
sudo systemctl status airflow-scheduler

# État des conteneurs Docker
docker ps

# Utilisation des ressources
htop
```

### 3. Redémarrer les services

```bash
# Redémarrer Airflow
sudo systemctl restart airflow-webserver
sudo systemctl restart airflow-scheduler

# Redémarrer un conteneur Docker
docker restart ml-predict
docker restart mlflow
```

### 4. Mettre à jour les DAGs

```bash
# Récupérer les dernières modifications
cd /home/ubuntu/JUIL25-CMLOPS-RAKUTEN
git pull origin main

# Copier les DAGs mis à jour
cp dags/dag_prediction.py ~/airflow/dags/
cp dags/dag_retraining.py ~/airflow/dags/

# Airflow détectera automatiquement les changements
# Ou forcer le rechargement :
sudo systemctl restart airflow-scheduler
```

---

## 🐛 Troubleshooting

### Problème : DAGs non détectés

**Symptôme** : `airflow dags list` ne montre pas les DAGs

**Solutions** :
```bash
# Vérifier le chemin des DAGs
ls -la ~/airflow/dags/

# Vérifier les erreurs d'import
airflow dags list-import-errors

# Vérifier les permissions
chmod 644 ~/airflow/dags/*.py

# Redémarrer le scheduler
sudo systemctl restart airflow-scheduler
```

### Problème : Erreur "No module named 'boto3'"

**Symptôme** : Erreur d'import dans les logs

**Solution** :
```bash
# Activer l'environnement virtuel
source ~/airflow-venv/bin/activate

# Installer les dépendances manquantes
pip install boto3 pandas mlflow

# Redémarrer Airflow
sudo systemctl restart airflow-scheduler
```

### Problème : Erreur S3 "NoCredentialsError"

**Symptôme** : `Unable to locate credentials`

**Solutions** :
```bash
# Option 1 : Vérifier IAM Role
aws sts get-caller-identity

# Option 2 : Configurer AWS CLI
aws configure

# Option 3 : Vérifier les variables d'environnement
env | grep AWS
```

### Problème : "make: command not found"

**Symptôme** : Les tâches utilisant `make` échouent

**Solution** :
```bash
# Installer make
sudo apt-get install make

# Vérifier l'installation
make --version
```

### Problème : Docker permission denied

**Symptôme** : `permission denied while trying to connect to the Docker daemon`

**Solution** :
```bash
# Ajouter l'utilisateur au groupe docker
sudo usermod -aG docker ubuntu

# Se déconnecter et reconnecter
exit
# Puis se reconnecter via SSH

# Vérifier
docker ps
```

### Problème : Airflow UI inaccessible

**Symptôme** : Impossible d'accéder à http://<EC2_IP>:8080

**Solutions** :
```bash
# Vérifier que le webserver est démarré
sudo systemctl status airflow-webserver

# Vérifier que le port est ouvert
sudo netstat -tulpn | grep 8080

# Vérifier le Security Group EC2
# Port 8080 doit être ouvert pour votre IP

# Vérifier les logs
sudo journalctl -u airflow-webserver -n 50
```

---

## 📋 Checklist de déploiement

### Avant le déploiement

- [ ] Instance EC2 créée et accessible
- [ ] Security Group configuré (ports 22, 8080, 5000)
- [ ] IAM Role ou credentials AWS configurés
- [ ] Accès au bucket S3 vérifié

### Installation

- [ ] Système mis à jour
- [ ] Docker installé et configuré
- [ ] Airflow installé dans un venv
- [ ] Base de données Airflow initialisée
- [ ] Utilisateur admin créé

### Configuration

- [ ] Repository cloné
- [ ] Variables d'environnement définies
- [ ] Images Docker construites
- [ ] DAGs copiés dans ~/airflow/dags/

### Services

- [ ] Services systemd créés
- [ ] Services activés au démarrage
- [ ] Services démarrés
- [ ] MLflow démarré (optionnel)

### Tests

- [ ] DAGs détectés par Airflow
- [ ] Pas d'erreur d'import
- [ ] Test manuel du DAG 1 réussi
- [ ] Test manuel du DAG 2 réussi
- [ ] Interface web accessible

### Production

- [ ] DAGs activés (unpaused)
- [ ] Schedule configuré
- [ ] Monitoring en place
- [ ] Logs vérifiés

---

## 🔐 Sécurité

### Bonnes pratiques

1. **Changer les mots de passe par défaut**
   ```bash
   # Changer le mot de passe admin Airflow
   airflow users update-password -u admin
   ```

2. **Restreindre l'accès au Security Group**
   - Port 8080 : Seulement votre IP
   - Port 22 : Seulement votre IP

3. **Utiliser IAM Roles plutôt que des credentials**
   - Pas de credentials hardcodés
   - Rotation automatique

4. **Activer HTTPS pour Airflow UI**
   ```bash
   # Utiliser un reverse proxy (nginx) avec SSL
   ```

5. **Sauvegardes régulières**
   ```bash
   # Sauvegarder la base de données Airflow
   airflow db backup
   ```

---

## 📚 Ressources

- [Documentation Airflow](https://airflow.apache.org/docs/)
- [AWS EC2 Documentation](https://docs.aws.amazon.com/ec2/)
- [Docker Documentation](https://docs.docker.com/)
- [MLflow Documentation](https://mlflow.org/docs/)

---

## 🎯 Résumé des commandes essentielles

```bash
# Démarrer/Arrêter Airflow
sudo systemctl start airflow-webserver
sudo systemctl start airflow-scheduler
sudo systemctl stop airflow-webserver
sudo systemctl stop airflow-scheduler

# Voir les logs
sudo journalctl -u airflow-scheduler -f
sudo journalctl -u airflow-webserver -f

# Gérer les DAGs
airflow dags list
airflow dags unpause prediction_weekly
airflow dags trigger prediction_weekly
airflow dags list-runs -d prediction_weekly

# Tester les DAGs
airflow dags test prediction_weekly 2025-01-01
airflow tasks test prediction_weekly download_from_s3 2025-01-01

# Mettre à jour les DAGs
cd /home/ubuntu/JUIL25-CMLOPS-RAKUTEN
git pull
cp dags/*.py ~/airflow/dags/
sudo systemctl restart airflow-scheduler
```

---

**Date de création** : 2025-11-30  
**Version** : 1.0  
**Auteur** : Équipe MLOps Rakuten  
**Status** : Production Ready ✅
