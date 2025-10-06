#!/bin/bash

echo "🧹 Nettoyage complet de Docker..."

# Arrêter tous les containers
echo "▶️  Arrêt de tous les containers..."
docker-compose down --remove-orphans

# Supprimer toutes les images liées au projet
echo "▶️  Suppression des images du projet..."
docker rmi -f docker-preprocessing docker-train docker-train-gpu docker-predict docker-test 2>/dev/null || true

# Nettoyer les images non utilisées
echo "▶️  Nettoyage des images non utilisées..."
docker image prune -f

# Nettoyer les volumes non utilisés
echo "▶️  Nettoyage des volumes non utilisés..."
docker volume prune -f

# Nettoyer les réseaux non utilisés
echo "▶️  Nettoyage des réseaux non utilisés..."
docker network prune -f

echo "✅ Nettoyage terminé !"
echo ""
echo "Pour relancer le pipeline :"
echo "./run.sh --gpu"