# 📧 Configuration des Notifications Email

## Configuration rapide avec Gmail

### Étape 1 : Créer un mot de passe d'application Gmail

1. **Activer l'authentification à 2 facteurs** :
   - Aller sur : https://myaccount.google.com/security
   - Activer "Validation en deux étapes"

2. **Créer un mot de passe d'application** :
   - Aller sur : https://myaccount.google.com/apppasswords
   - Sélectionnez "Mail" comme app
   - Sélectionnez "Autre (nom personnalisé)" comme appareil
   - Nommez-le : `Rakuten ML`
   - Cliquez sur "Générer"
   - **Copiez le mot de passe** (16 caractères, exemple : `abcd efgh ijkl mnop`)

### Étape 2 : Configurer le fichier .env

```bash
# Créer le fichier .env
cp .env.example .env
nano .env
```

Remplissez avec vos informations :

```bash
# Votre email Gmail
SMTP_SENDER=votre.email@gmail.com

# Email(s) où recevoir les notifications
# Un seul email :
NOTIFICATION_EMAIL=votre.email@gmail.com

# OU plusieurs emails séparés par virgule :
NOTIFICATION_EMAIL=email1@gmail.com,email2@gmail.com,email3@company.com

# OU plusieurs emails séparés par point-virgule :
NOTIFICATION_EMAIL=email1@gmail.com;email2@outlook.com;email3@free.fr

# Configuration Gmail (ne pas modifier)
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587

# Mot de passe d'application (collé sans espaces)
SMTP_PASSWORD=abcdefghijklmnop
```

### Étape 3 : Tester la configuration

```bash
# Redémarrer les services
docker-compose down
docker-compose build
docker-compose up -d

# Lancer un entraînement test
make train-gpu

# Vérifier les logs
docker logs -f ml-train-gpu | grep -i email
```

Vous devriez voir :
```
✅ Email notification sent to votre.email@gmail.com
```

---

## Configuration avec Outlook/Hotmail

Dans votre `.env` :

```bash
SMTP_SENDER=votre.email@outlook.com
NOTIFICATION_EMAIL=votre.email@outlook.com
SMTP_SERVER=smtp-mail.outlook.com
SMTP_PORT=587
SMTP_PASSWORD=votre_mot_de_passe
```

---

## Configuration avec un autre provider

### OVH
```bash
SMTP_SERVER=ssl0.ovh.net
SMTP_PORT=587
```

### Free
```bash
SMTP_SERVER=smtp.free.fr
SMTP_PORT=587
```

### Orange
```bash
SMTP_SERVER=smtp.orange.fr
SMTP_PORT=587
```

---

## Format de l'email reçu

Vous recevrez un email HTML formaté avec :

```
🎉 Entraînement ML COMPLETED

Métriques d'entraînement :
• LSTM Accuracy: 68.81%
• MobileNetV2 Accuracy: 28.15%
• Durée totale: 13.7 minutes (824.5s)
• Étape: all

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Timestamp: 2025-11-11 20:05:45
Projet: Rakuten Classification ML

[📊 Voir le Dashboard Grafana]
```

---

## Dépannage

### ❌ Problème : "Authentication failed"

**Cause** : Mot de passe incorrect

**Solution** :
1. Vérifiez que vous utilisez un **mot de passe d'application**, pas votre mot de passe Gmail normal
2. Supprimez les espaces du mot de passe dans `.env`
3. Recréez un nouveau mot de passe d'application

---

### ❌ Problème : "SMTPAuthenticationError"

**Gmail** :
- Vérifiez que l'authentification à 2 facteurs est activée
- Utilisez un mot de passe d'application

**Outlook** :
- Activez "Permettre aux applications moins sécurisées" dans les paramètres

---

### ❌ Problème : "Connection refused"

**Cause** : Mauvaise configuration serveur/port

**Solution** :
Vérifiez les valeurs pour votre provider :
```bash
# Gmail
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587

# Outlook
SMTP_SERVER=smtp-mail.outlook.com
SMTP_PORT=587
```

---

### ❌ Problème : Email dans les spams

**Solution** :
1. Marquez le premier email comme "Pas un spam"
2. Ajoutez l'adresse d'envoi dans vos contacts
3. Créez un filtre pour déplacer automatiquement vers un dossier

---

## Test manuel

Tester l'envoi d'email sans lancer d'entraînement :

```python
# test_email.py
import smtplib
from email.mime.text import MIMEText

SMTP_SENDER = "votre.email@gmail.com"

# Un seul destinataire
NOTIFICATION_EMAIL = "votre.email@gmail.com"

# OU plusieurs destinataires
# NOTIFICATION_EMAIL = "email1@gmail.com,email2@gmail.com,email3@company.com"

SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_PASSWORD = "votre_mot_de_passe_app"

# Parse multiple emails
email_list = [e.strip() for e in NOTIFICATION_EMAIL.replace(';', ',').split(',') if e.strip()]

msg = MIMEText("🎉 Test de notification Rakuten ML")
msg['Subject'] = "Test Email Rakuten ML"
msg['From'] = SMTP_SENDER
msg['To'] = ', '.join(email_list)

with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
    server.starttls()
    server.login(SMTP_SENDER, SMTP_PASSWORD)
    server.send_message(msg)
    print(f"✅ Email envoyé à {len(email_list)} destinataire(s) !")
```

```bash
python test_email.py
```

---

## Sécurité

⚠️ **IMPORTANT** :

1. **Ne commitez JAMAIS le fichier `.env`** sur Git
2. Le fichier `.env` est déjà dans `.gitignore`
3. Ne partagez jamais votre mot de passe d'application
4. Utilisez des mots de passe d'application dédiés (pas votre mot de passe principal)

---

## FAQ

### ❓ Puis-je envoyer à plusieurs personnes ?

**Oui !** Plusieurs formats supportés :

```bash
# Séparation par virgule
NOTIFICATION_EMAIL=alice@gmail.com,bob@outlook.com,charlie@company.com

# OU séparation par point-virgule
NOTIFICATION_EMAIL=alice@gmail.com;bob@outlook.com;charlie@company.com

# OU mélange (nettoyé automatiquement)
NOTIFICATION_EMAIL=alice@gmail.com, bob@outlook.com; charlie@company.com
```

Le système :
- ✅ Supprime automatiquement les espaces
- ✅ Accepte `,` et `;` comme séparateurs
- ✅ Envoie à tous en un seul email (tous en destinataires)
- ✅ Log le nombre de destinataires

### ❓ Combien de destinataires maximum ?

**Limites par provider** :
- Gmail : 100 destinataires/email (largement suffisant)
- Outlook : 500 destinataires/email
- Serveurs SMTP pro : Variable selon configuration

### ❓ Les destinataires voient-ils les autres emails ?

**Oui**, tous les emails apparaissent dans le champ "À:" (To).

Si vous voulez masquer les destinataires, vous pouvez :
1. Envoyer des emails séparés (requiert modification du code)
2. Utiliser une liste de diffusion (mailing list)
3. Utiliser le BCC (Copie cachée) - non implémenté actuellement

### ❓ Puis-je mélanger Gmail et Outlook ?

**Oui**, vous pouvez envoyer depuis Gmail vers n'importe quel provider :

```bash
SMTP_SENDER=votre.email@gmail.com
SMTP_PASSWORD=votre_mot_de_passe_app_gmail

NOTIFICATION_EMAIL=email1@gmail.com,email2@outlook.com,email3@free.fr,email4@company.com
```

---

## Résumé

| Provider | Serveur SMTP | Port | Mot de passe |
|----------|-------------|------|--------------|
| **Gmail** | smtp.gmail.com | 587 | Mot de passe d'application |
| **Outlook** | smtp-mail.outlook.com | 587 | Mot de passe normal |
| **OVH** | ssl0.ovh.net | 587 | Mot de passe normal |

**Configuration recommandée : Gmail** ✅

**Destinataires multiples : ✅ Supporté** (séparés par `,` ou `;`)
