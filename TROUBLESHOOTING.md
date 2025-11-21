# 🔧 Guide de Dépannage - Erreurs Courantes

## ❌ Erreur : "Name or service not known"

### 🔍 Symptôme
```
URLError: <urlopen error [Errno -2] Name or service not known>
Failed to push metrics to Pushgateway
Failed to send API webhook: Failed to resolve 'api'
```

### 📋 Cause
Les services **Pushgateway** et **API** ne sont pas démarrés. Le conteneur d'entraînement ne peut pas les atteindre sur le réseau Docker.

### ✅ Solution Rapide

**Option 1 : Utiliser la commande automatique (RECOMMANDÉ)**
```bash
# La commande vérifie et démarre automatiquement l'infrastructure
make train-gpu
```

**Option 2 : Démarrer manuellement tout**
```bash
# 1. Démarrer toute l'infrastructure
make full-stack

# 2. Attendre 5 secondes que tout démarre
sleep 5

# 3. Lancer l'entraînement
make train-gpu
```

**Option 3 : Démarrer séparément**
```bash
# 1. Monitoring
make monitoring

# 2. API
docker-compose up -d api

# 3. Vérifier que tout tourne
docker-compose ps

# 4. Lancer l'entraînement
make train-gpu
```

### 🔎 Vérification
```bash
# Vérifier que tous les services sont démarrés
docker-compose ps

# Devrait afficher :
# ✅ mlflow          Up
# ✅ prometheus      Up
# ✅ pushgateway     Up
# ✅ grafana         Up
# ✅ node-exporter   Up
# ✅ ml-api          Up
```

---

## ❌ Erreur : "make: *** No rule to make target 'gpu'"

### 🔍 Symptôme
```bash
$ make train gpu
make: *** No rule to make target 'gpu'.  Stop.
```

### 📋 Cause
Mauvaise syntaxe de commande. Le tiret `-` est nécessaire.

### ✅ Solution
```bash
# ❌ INCORRECT
make train gpu

# ✅ CORRECT
make train-gpu
```

---

## ❌ Erreur : "Container ml-train-gpu exited with code 1"

### 🔍 Symptôme
L'entraînement s'arrête brutalement avec un code d'erreur.

### 📋 Causes possibles

#### 1. Infrastructure non démarrée
```bash
# Vérifier
docker-compose ps | grep -E "(pushgateway|ml-api)"

# Solution : Démarrer l'infrastructure
make full-stack
```

#### 2. Problème GPU
```bash
# Vérifier les GPUs disponibles
nvidia-smi

# Vérifier que Docker peut accéder au GPU
docker run --rm --gpus all nvidia/cuda:12.3.0-base-ubuntu22.04 nvidia-smi

# Si erreur : installer nvidia-container-toolkit
# https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html
```

#### 3. Erreur Python dans le code
```bash
# Voir les logs complets
docker logs ml-train-gpu

# Ou en temps réel
docker logs -f ml-train-gpu
```

---

## ❌ Erreur : Email non reçu

### 🔍 Symptôme
L'entraînement se termine mais aucun email n'arrive.

### 📋 Diagnostic

#### 1. Vérifier la configuration
```bash
# Vérifier que les variables sont dans .env
cat .env | grep -E "(SMTP_|NOTIFICATION_EMAIL)"

# Devrait afficher :
# SMTP_SENDER=votre.email@gmail.com
# NOTIFICATION_EMAIL=destinataire@gmail.com
# SMTP_SERVER=smtp.gmail.com
# SMTP_PORT=587
# SMTP_PASSWORD=votre_mot_de_passe_app
```

#### 2. Vérifier les logs
```bash
# Chercher les messages email dans les logs
docker logs ml-train-gpu | grep -i email

# Devrait afficher :
# ✅ Email notification sent to X recipient(s): email1@gmail.com, ...
```

#### 3. Problèmes courants

**Aucun log d'email → Variables non configurées**
```bash
# Solution : Créer/éditer le .env
cp .env.example .env
nano .env

# Redémarrer
docker-compose down
docker-compose up -d
```

**"Authentication failed" → Mauvais mot de passe**
```bash
# Gmail : Utilisez un mot de passe d'application
# https://myaccount.google.com/apppasswords

# Outlook : Utilisez votre mot de passe normal
```

**"Connection refused" → Mauvais serveur SMTP**
```bash
# Gmail
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587

# Outlook
SMTP_SERVER=smtp-mail.outlook.com
SMTP_PORT=587
```

#### 4. Test manuel
```bash
# Créer un script de test
cat > test_email.py << 'EOF'
import smtplib
from email.mime.text import MIMEText

SMTP_SENDER = "votre.email@gmail.com"
NOTIFICATION_EMAIL = "votre.email@gmail.com"
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_PASSWORD = "votre_mot_de_passe_app"

msg = MIMEText("Test Rakuten ML")
msg['Subject'] = "Test"
msg['From'] = SMTP_SENDER
msg['To'] = NOTIFICATION_EMAIL

with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
    server.starttls()
    server.login(SMTP_SENDER, SMTP_PASSWORD)
    server.send_message(msg)
    print("✅ Email envoyé !")
EOF

# Exécuter
python test_email.py
```

---

## ❌ Erreur : "Permission denied" sur les fichiers

### 🔍 Symptôme
```
PermissionError: [Errno 13] Permission denied: '/app/models/...'
```

### 📋 Cause
Problème de permissions entre l'hôte et le conteneur Docker.

### ✅ Solution
```bash
# Vérifier les UID/GID actuels
id

# Exporter dans .env
echo "UID=$(id -u)" >> .env
echo "GID=$(id -g)" >> .env

# Reconstruire les images
docker-compose down
docker-compose build
```

---

## ❌ Erreur : MLflow connection refused

### 🔍 Symptôme
```
ConnectionError: HTTPConnectionPool(host='mlflow', port=5000)
```

### 📋 Cause
MLflow n'est pas démarré.

### ✅ Solution
```bash
# Vérifier
docker-compose ps mlflow

# Si non démarré
docker-compose up -d mlflow

# Attendre 10 secondes
sleep 10

# Vérifier l'accès
curl http://localhost:5000/health
```

---

## 🔍 Commandes de Diagnostic

### Vérifier l'état de tous les services
```bash
docker-compose ps
```

### Voir les logs d'un service
```bash
# Training GPU
docker logs -f ml-train-gpu

# API
docker logs -f ml-api

# Pushgateway
docker logs -f pushgateway

# Tous les services
docker-compose logs -f
```

### Vérifier le réseau Docker
```bash
# Voir le réseau
docker network ls | grep rakuten

# Inspecter le réseau
docker network inspect juil25-cmlops-rakuten_rakuten-net

# Vérifier qu'un conteneur est dans le réseau
docker inspect ml-train-gpu | grep NetworkMode
```

### Tester la connectivité entre conteneurs
```bash
# Depuis le conteneur d'entraînement, tester l'API
docker exec ml-train-gpu ping -c 2 api

# Tester Pushgateway
docker exec ml-train-gpu ping -c 2 pushgateway
```

### Vérifier les métriques Prometheus
```bash
# Via curl depuis l'hôte
curl http://localhost:9091/metrics

# Chercher les métriques ML
curl http://localhost:9091/metrics | grep ml_
```

---

## 📊 Ordre de Démarrage Recommandé

```bash
# 1. Infrastructure de monitoring
make monitoring
# ✅ MLflow, Prometheus, Pushgateway, Grafana, Node Exporter

# 2. API (webhook pour notifications)
docker-compose up -d api
# ✅ API sur port 8000

# 3. Vérifier que tout tourne
docker-compose ps
# Attendre 5-10 secondes

# 4. Lancer l'entraînement
make train-gpu
# ✅ Tout fonctionne !
```

**OU** en une seule commande :
```bash
make full-stack && sleep 5 && make train-gpu
```

---

## 🆘 Réinitialisation Complète

Si rien ne fonctionne, réinitialiser complètement :

```bash
# 1. Tout arrêter
docker-compose down

# 2. Supprimer les conteneurs et volumes
docker-compose down -v

# 3. Nettoyer les images
docker system prune -a --volumes

# 4. Reconstruire tout
docker-compose build --no-cache

# 5. Redémarrer proprement
make full-stack
sleep 10
make train-gpu
```

---

## 📚 Ressources

- **Documentation complète** : `NOTIFICATIONS.md`
- **Configuration email** : `EMAIL_SETUP.md`
- **Guide rapide email** : `QUICK_START_EMAIL.md`
- **Commandes disponibles** : `make help`
