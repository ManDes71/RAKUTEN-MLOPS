# 🔔 Système de Notifications d'Entraînement

Ce document explique comment configurer les 3 canaux de notification pour l'entraînement ML.

## 📋 Vue d'ensemble

Le système de notification envoie des alertes via :
1. **Fichier de statut** (`artifacts/training_status.json`) - Toujours actif
2. **Slack** - Notifications temps réel dans un channel
3. **Grafana Alerts** - Monitoring intégré avec Prometheus

---

## 1️⃣ Fichier de statut (Toujours actif)

### Fonctionnement
- Écrit automatiquement dans `artifacts/training_status.json`
- Mis à jour en temps réel : `running`, `completed`, `failed`
- Accessible via l'API : `GET http://localhost:8000/train/status`

### Exemple de réponse
```json
{
  "status": "completed",
  "timestamp": "2025-11-11T19:30:45.123456",
  "metrics": {
    "lstm_accuracy": 0.6881,
    "mobilenetv2_accuracy": 0.2815,
    "total_duration": 824.54
  },
  "error": null
}
```

### Polling côté client
```javascript
// Vérifier toutes les 30 secondes
setInterval(async () => {
    const response = await fetch('http://localhost:8000/train/status');
    const data = await response.json();
    
    if (data.status === 'completed') {
        alert('🎉 Entraînement terminé !');
        console.log('Métriques:', data.metrics);
    }
}, 30000);
```

---

## 2️⃣ Notifications Slack

### Configuration rapide

#### Étape 1 : Créer un Incoming Webhook Slack
1. Aller sur : https://api.slack.com/messaging/webhooks
2. Cliquer sur "Create your Slack app"
3. Choisir "From scratch"
4. Nommer l'app (ex: "Rakuten ML Bot")
5. Sélectionner votre workspace
6. Activer "Incoming Webhooks"
7. Cliquer sur "Add New Webhook to Workspace"
8. Choisir le channel (ex: `#ml-training`)
9. Copier l'URL du webhook

#### Étape 2 : Configurer les variables d'environnement

Créer un fichier `.env` à la racine du projet :

```bash
# Copier l'exemple
cp .env.example .env

# Éditer et ajouter votre webhook Slack
nano .env
```

Ajouter :
```bash
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/T00000000/B00000000/XXXXXXXXXXXXXXXXXXXX
```

#### Étape 3 : Redémarrer le conteneur d'entraînement

```bash
docker-compose down
docker-compose up -d
```

### Format du message Slack

Le message Slack contiendra :
```
🎉 Entraînement ML terminé

LSTM Accuracy: 68.81%
MobileNetV2 Accuracy: 28.15%
Durée totale: 13.7 min
Status: ✅ COMPLETED

Timestamp: 2025-11-11 19:30:45
```

---

## 3️⃣ Alertes Grafana

### Configuration

Les alertes Grafana sont automatiquement provisionnées au démarrage.

#### Alertes configurées

1. **ML Training Completed** (Info)
   - Déclenché quand : `ml_last_training_timestamp` change
   - Délai : 30 secondes
   - Message : 🎉 Entraînement ML terminé avec succès

2. **ML Training Failed** (Critical)
   - Déclenché quand : `ml_training_success == 0`
   - Délai : 1 minute
   - Message : ❌ Entraînement ML échoué

3. **Low Training Accuracy** (Warning)
   - Déclenché quand : `ml_validation_final_accuracy < 0.5`
   - Délai : 2 minutes
   - Message : ⚠️ Accuracy d'entraînement faible détectée

### Configurer les notifications Grafana

#### Via Slack

1. Ouvrir Grafana : http://localhost:3000
2. Aller dans **Alerting** → **Contact points**
3. Le contact point "slack-ml-team" existe déjà
4. Ajouter votre webhook Slack dans les variables d'environnement :

```bash
# Dans .env
GRAFANA_SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...
```

5. Redémarrer Grafana :
```bash
docker-compose restart grafana
```

#### Via Email

1. Configurer l'email dans `.env` :
```bash
# Un seul destinataire
GRAFANA_ALERT_EMAIL=votre-email@example.com

# OU plusieurs destinataires (séparés par virgule)
GRAFANA_ALERT_EMAIL=admin@company.com,dev@company.com,ops@company.com
```

⚠️ **Note** : Grafana supporte nativement les emails multiples dans le champ d'alerte.

2. Configurer le serveur SMTP de Grafana dans `docker-compose.yml` :
```yaml
grafana:
  environment:
    - GF_SMTP_ENABLED=true
    - GF_SMTP_HOST=smtp.gmail.com:587
    - GF_SMTP_USER=your-email@gmail.com
    - GF_SMTP_PASSWORD=your-app-password
    - GF_SMTP_FROM_ADDRESS=noreply@rakuten-ml.com
```

---

## 🧪 Tester les notifications

### Test complet

```bash
# Lancer un entraînement
make train-gpu

# Suivre les logs
docker logs -f ml-train-gpu
```

Vous devriez recevoir :
1. ✅ Mise à jour de `artifacts/training_status.json`
2. 📱 Message Slack (si configuré)
3. 📊 Alerte Grafana (si configuré)

### Test manuel de l'API

```bash
# Vérifier le statut
curl http://localhost:8000/train/status | jq

# Simuler un webhook
curl -X POST http://localhost:8000/webhooks/training-complete \
  -H "Content-Type: application/json" \
  -d '{
    "status": "completed",
    "timestamp": "2025-11-11T19:30:45",
    "metrics": {
      "lstm_accuracy": 0.68,
      "mobilenetv2_accuracy": 0.28,
      "total_duration": 824.5
    }
  }'
```

---

## 🔍 Dépannage

### Slack ne reçoit pas de notifications

1. Vérifier que `SLACK_WEBHOOK_URL` est bien défini :
   ```bash
   docker exec ml-train-gpu printenv | grep SLACK
   ```

2. Tester le webhook manuellement :
   ```bash
   curl -X POST $SLACK_WEBHOOK_URL \
     -H "Content-Type: application/json" \
     -d '{"text": "Test de notification"}'
   ```

3. Vérifier les logs :
   ```bash
   docker logs ml-train-gpu | grep -i slack
   ```

### Grafana n'envoie pas d'alertes

1. Vérifier que Prometheus collecte les métriques :
   ```bash
   curl http://localhost:9090/api/v1/query?query=ml_last_training_timestamp
   ```

2. Vérifier les alertes dans Grafana :
   - Aller dans **Alerting** → **Alert rules**
   - Vérifier que les règles sont "Active"

3. Tester les contact points :
   - Aller dans **Alerting** → **Contact points**
   - Cliquer sur "Test" à côté de "slack-ml-team"

### L'API ne reçoit pas le webhook

1. Vérifier que l'API est accessible depuis le conteneur :
   ```bash
   docker exec ml-train-gpu curl http://api:8000/health
   ```

2. Vérifier les logs de l'API :
   ```bash
   docker logs api | grep webhook
   ```

---

## 📊 Monitoring complet

Pour un monitoring complet de l'entraînement :

1. **Temps réel** : Logs Docker
   ```bash
   docker logs -f ml-train-gpu
   ```

2. **Fichier de statut** : API
   ```bash
   watch -n 5 'curl -s http://localhost:8000/train/status | jq'
   ```

3. **Métriques détaillées** : Grafana
   - Dashboard : http://localhost:3000/d/ml-training
   - Alertes : http://localhost:3000/alerting/list

4. **Notifications push** : Slack
   - Messages automatiques dans votre channel

---

## 🎯 Résumé

| Canal | Temps réel | Configuration | Besoin réseau | Recommandation |
|-------|-----------|---------------|---------------|----------------|
| **Fichier statut** | ✅ Oui | ✅ Aucune | ❌ Non | 🟢 Toujours actif |
| **Slack** | ✅ Oui | 🟡 Webhook URL | ✅ Internet | 🔵 Équipes |
| **Grafana** | ✅ Oui | 🟡 SMTP (email) | ✅ Internet | 🟣 Production |

**Recommandation** : Activer les 3 pour une couverture complète !
