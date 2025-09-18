#!/bin/bash
# Exécuter le conteneur de prétraitement
echo "Exécution du prétraitement..."
docker run --rm \
  -v /app/data/raw:/app/data/raw \
  -v /app/data/preprocessed:/app/data/preprocessed \
  docker-preprocessing

# Exécuter le conteneur d'entraînement
echo "Exécution de l'entraînement..."
docker run --rm \
  -v /app/data/preprocessed:/app/data/preprocessed \
  -v /app/models:/app/models \
  docker-train

# Exécuter le conteneur de prédiction
echo "Exécution de la prédiction..."
docker run --rm \
  -v /app/data/preprocessed:/app/data/preprocessed \
  -v /app/models:/app/models \
  -v /app/predictions:/app/predictions \
  docker-predict