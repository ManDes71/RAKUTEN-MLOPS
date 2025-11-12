# 🚀 Quick Start - Notifications Email Multiples

## ⚡ Configuration en 2 minutes

### 1. Créer mot de passe d'application Gmail

```
https://myaccount.google.com/apppasswords
→ Créer "Rakuten ML"
→ Copier le mot de passe (16 caractères)
```

### 2. Éditer `.env`

```bash
cp .env.example .env
nano .env
```

### 3. Remplir la configuration

```bash
# Email d'envoi (votre Gmail)
SMTP_SENDER=votre.email@gmail.com

# Destinataires (UN OU PLUSIEURS)
# Un seul :
NOTIFICATION_EMAIL=votre.email@gmail.com

# Plusieurs (virgule) :
NOTIFICATION_EMAIL=alice@gmail.com,bob@outlook.com,charlie@company.com

# Plusieurs (point-virgule) :
NOTIFICATION_EMAIL=alice@gmail.com;bob@outlook.com;charlie@company.com

# Serveur SMTP (Gmail)
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587

# Mot de passe d'application (sans espaces)
SMTP_PASSWORD=abcdefghijklmnop
```

### 4. Redémarrer et tester

```bash
docker-compose down
docker-compose up -d
make train-gpu
```

---

## 📧 Formats d'emails multiples supportés

| Format | Exemple | Statut |
|--------|---------|--------|
| Virgule | `a@x.com,b@y.com,c@z.com` | ✅ Supporté |
| Point-virgule | `a@x.com;b@y.com;c@z.com` | ✅ Supporté |
| Mélange | `a@x.com, b@y.com; c@z.com` | ✅ Supporté |
| Avec espaces | `a@x.com , b@y.com ; c@z.com` | ✅ Nettoyé auto |

---

## 📊 Comportement

- **Tous les destinataires** reçoivent le **même email**
- Envoyé en **un seul message** (pas d'emails séparés)
- Tous les emails apparaissent dans le champ **"À:"** (visibles)
- **Limite Gmail** : 100 destinataires/email (largement suffisant)

---

## ✅ Email reçu

```
De: votre.email@gmail.com
À: alice@gmail.com, bob@outlook.com, charlie@company.com
Sujet: 🎉 Rakuten ML - Entraînement completed

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎉 Entraînement ML COMPLETED

Métriques d'entraînement :
• LSTM Accuracy: 68.81%
• MobileNetV2 Accuracy: 28.15%
• Durée totale: 13.7 minutes
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[📊 Voir le Dashboard Grafana]
```

---

## 🔍 Vérifier les logs

```bash
# Voir si l'email est envoyé
docker logs ml-train-gpu | grep -i email

# Sortie attendue :
✅ Email notification sent to 3 recipient(s): alice@gmail.com, bob@outlook.com, charlie@company.com
```

---

## ❓ Questions fréquentes

### Les autres voient-ils mon email ?
**Oui**, tous les destinataires voient tous les emails dans le champ "À:".
Pour masquer : utilisez BCC (non implémenté) ou une mailing list.

### Puis-je mélanger Gmail et Outlook ?
**Oui** ! L'envoi se fait depuis Gmail, mais les destinataires peuvent être n'importe quel provider.

### Combien de destinataires maximum ?
- **Gmail** : 100/email
- **Outlook** : 500/email
- **Serveur SMTP pro** : Variable

---

## 🐛 Dépannage

### Erreur : "Authentication failed"
→ Utilisez un **mot de passe d'application**, pas votre mot de passe Gmail normal

### Erreur : "No valid email addresses"
→ Vérifiez le format dans `.env` (pas de guillemets, pas de sauts de ligne)

### Email non reçu
1. Vérifiez les **logs** : `docker logs ml-train-gpu | grep email`
2. Vérifiez vos **spams**
3. Testez avec le script `test_email.py` du guide complet

---

## 📚 Documentation complète

Pour plus de détails, voir :
- **EMAIL_SETUP.md** - Guide complet avec tous les providers
- **NOTIFICATIONS.md** - Tous les systèmes de notification
