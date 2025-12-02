#!/bin/bash
# Script de test complet du drift monitoring avec les nouveaux paramètres

set -e

echo "🧪 Test du Drift Monitoring - 4 Semaines (0%, 2%, 8%, 30%)"
echo "=========================================================="

# 1. Régénération des semaines
echo ""
echo "📦 Étape 1 : Régénération des semaines simulées..."
PYTHONPATH=. python scripts/manage_simulated_weeks.py generate --force

# Vérification
echo "✅ Vérification des semaines générées:"
for week in week_00 week_01 week_02 week_03; do
    if [ -f "data/simulated_weeks/$week/metadata.json" ]; then
        bias=$(cat "data/simulated_weeks/$week/metadata.json" | grep '"bias"' | head -1)
        echo "  - $week: $bias"
    else
        echo "  ❌ $week: MANQUANT"
    fi
done

# Vérifier qu'il n'y a pas de week_04
if [ -d "data/simulated_weeks/week_04" ]; then
    echo "  ⚠️  week_04 existe encore (devrait être supprimé)"
fi

# 2. Upload S3
echo ""
read -p "📤 Étape 2 : Uploader vers S3 ? [y/N] " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    aws s3 sync data/simulated_weeks s3://mlops-dvc-s3store/simulated_weeks --delete
    echo "✅ Upload S3 terminé"
fi

# 3. Reconstruction de l'image Docker
echo ""
echo "🐳 Étape 3 : Reconstruction de l'image drift-monitor..."
make build-drift-report

# 4. Reset à la semaine 0
echo ""
echo "🔄 Étape 4 : Reset à la semaine 0..."
echo '{"next_index": 0}' > artifacts/simulated_weeks_state.json
aws s3 sync s3://mlops-dvc-s3store/simulated_weeks/week_00/ s3://mlops-dvc-s3store/last-week/ --delete
aws s3 sync s3://mlops-dvc-s3store/last-week data/last-week --delete

echo "✅ Semaine active:"
cat data/last-week/metadata.json | grep -E '(week_name|bias)' || cat data/last-week/metadata.json

# 5. Nettoyage des rapports
echo ""
read -p "🗑️  Étape 5 : Nettoyer les anciens rapports Evidently ? [y/N] " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    rm -rf artifacts/evidently_reports/*
    rm -rf artifacts/evidently_workspace/*
    echo "✅ Rapports nettoyés"
fi

# 6. S'assurer que l'UI est démarrée
echo ""
echo "🌐 Étape 6 : Démarrage de l'UI Evidently..."
make drift-ui

# 7. Boucle de test
echo ""
echo "🔬 Étape 7 : Test des 4 semaines..."
echo ""

for week in 0 1 2 3; do
    echo "======================================"
    echo "🔍 Test de la semaine $week"
    echo "======================================"
    
    # Afficher les métadonnées
    echo ""
    echo "📊 Métadonnées de la semaine active:"
    cat data/last-week/metadata.json | grep -E '"(week_name|bias)"' | head -2
    
    # Générer le rapport
    echo ""
    echo "📈 Génération du rapport de drift..."
    make drift-report
    
    # Afficher les résultats
    echo ""
    echo "📋 Résultats du rapport:"
    latest_report=$(ls -t artifacts/evidently_reports/ | head -1)
    if [ -n "$latest_report" ]; then
        cat "artifacts/evidently_reports/$latest_report/summary.json" | grep -E '"(week_name|bias|dataset_drift|status)"' || echo "Voir le rapport complet"
    fi
    
    # Pause entre les semaines (sauf pour la dernière)
    if [ $week -lt 3 ]; then
        echo ""
        echo "⏸️  Appuyez sur Entrée pour passer à la semaine suivante..."
        read
        
        # Rotation
        echo "🔄 Rotation vers la semaine suivante..."
        python scripts/manage_simulated_weeks.py rotate
        aws s3 sync s3://mlops-dvc-s3store/last-week data/last-week --delete
    fi
    
    echo ""
done

echo ""
echo "======================================"
echo "✅ Tests terminés !"
echo "======================================"
echo ""
echo "📊 Consultez l'UI Evidently pour voir les rapports avec labels:"
echo "   → http://localhost:8001"
echo ""
echo "🔍 Les labels devraient être:"
echo "   - Week 00 - Baseline (pas de biais)"
echo "   - Week 01 - Biais 2%"
echo "   - Week 02 - Biais 8%"
echo "   - Week 03 - Biais 30%"
echo ""
