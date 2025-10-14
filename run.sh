#!/bin/bash
set -e  # arrêter le script si une commande échoue

# -------------------------------------
# Script pour exécuter le pipeline complet proprement
# -------------------------------------
# ./run.sh --gpu

# Définir les variables d'environnement UID et GID pour Docker
export DOCKER_UID=$(id -u)
export DOCKER_GID=$(id -g)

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

# Créer les répertoires si nécessaire et corriger les permissions
mkdir -p logs/ artifacts/ models/ data/preprocessed/ predictions/
sudo chown -R shaky:shaky logs/ artifacts/ models/ data/preprocessed/ predictions/ 

# 1️⃣ Préprocessing
echo "▶️  Étape 1 : Preprocessing"
#docker-compose run   preprocess
docker-compose run --rm --build preprocess

# 2️⃣ Entraînement
if [ "$USE_GPU" = true ]; then
    echo "▶️  Étape 2 : Training (GPU)"
    docker-compose run --rm --build train-gpu
    #docker-compose run   train-gpu
else
    echo "▶️  Étape 2 : Training (CPU)"
    #docker-compose run --rm --build  train
    docker-compose run --rm --build train
fi

# 3️⃣ Prédiction
echo "▶️  Étape 3 : Predict"
docker-compose run --rm --build  predict
#docker-compose run   predict


# 4️⃣ Tests
echo "▶️  Étape 4 : Tests"
#docker-compose run   test
docker-compose run --rm  --build test

echo "=============================="
echo "🎉 Pipeline complet exécuté avec succès !"
echo "=============================="

# bash run.sh
# bash run.sh --gpu