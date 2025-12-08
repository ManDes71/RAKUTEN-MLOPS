#!/bin/bash
# Script de reset du drift monitoring à la semaine 0

set -e  # Arrêt en cas d'erreur

echo "🧹 Nettoyage du drift monitoring..."

# 1. Reset de l'index de rotation. Le 1er step du dag hebdo effectue la rotation
echo "📝 Reset de l'index de rotation..."
echo '{"next_index": 3}' > artifacts/simulated_weeks_state.json

# 2. Copie de week_00 sur S3 (rotation S3 → S3)
echo "☁️  Copie de week_00 vers S3/last-week..."
aws s3 rm s3://mlops-dvc-s3store/last-week/ --recursive
aws s3 sync s3://mlops-dvc-s3store/simulated_weeks/week_00/ \
             s3://mlops-dvc-s3store/last-week/ --delete

# 3. Sync S3 → Local
echo "📥 Synchronisation S3 → Local..."
rm -f data/last-week/*
aws s3 sync s3://mlops-dvc-s3store/last-week data/last-week --delete

# 4. Nettoyage des rapports (optionnel)
echo ""
read -p "Supprimer les anciens rapports Evidently ? [y/N] " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "🗑️  Suppression des rapports..."
    rm -rf artifacts/evidently_reports/*
    rm -rf artifacts/evidently_workspace/*
    echo "✅ Rapports supprimés"
fi

echo ""
echo "✅ Reset terminé - Retour à la semaine 0"
echo "📊 Métadonnées de la semaine active :"
head -35 data/last-week/metadata.json

echo ""
echo "💡 Vous pouvez maintenant générer un nouveau rapport avec : make drift-report"
