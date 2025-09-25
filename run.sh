#!/bin/bash
set -e  # arrêter le script si une commande échoue

# -------------------------------------
# Script pour exécuter le pipeline complet proprement
# -------------------------------------

USE_GPU=false

for arg in "$@"; do
  case $arg in
    --gpu)
      USE_GPU=true
      shift
      ;;
    *)
      ;;
  esac
done

echo "=============================="
echo "Démarrage du pipeline ML complet"
echo "GPU mode : $USE_GPU"
echo "=============================="

# 0️⃣ Nettoyage des anciens volumes et logs
echo "🧹 Nettoyage des anciens fichiers de sortie..."
rm -rf data/preprocessed/*
rm -rf artifacts/*
rm -rf models/*
rm -rf predictions/*
rm -rf logs/*
echo "✅ Nettoyage terminé."

# 1️⃣ Préprocessing
echo "▶️  Étape 1 : Preprocessing"
docker-compose run --rm preprocess

# 2️⃣ Entraînement
if [ "$USE_GPU" = true ]; then
    echo "▶️  Étape 2 : Training (GPU)"
    docker-compose run --rm train-gpu
else
    echo "▶️  Étape 2 : Training (CPU)"
    docker-compose run --rm train
fi

# 3️⃣ Prédiction
echo "▶️  Étape 3 : Predict"
docker-compose run --rm predict

# 4️⃣ Tests
echo "▶️  Étape 4 : Tests"
docker-compose run --rm test

echo "=============================="
echo "🎉 Pipeline complet exécuté avec succès !"
echo "=============================="

# bash run.sh
# bash run.sh --gpu