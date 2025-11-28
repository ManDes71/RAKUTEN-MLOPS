#!/bin/bash
set -e

# # ============================================================== Récupération des modèles sauvegardés
# echo "$(printf '%*s' 120 | tr ' ' '=')"
# echo "Etape 1: Récupération de la dernière version des modèles sauvegardés"
# echo "$(printf '%*s' 120 | tr ' ' '=')"
# # dvc pull    # Valable dans le cadre d'une prod et non d'une pré-prod comme ici

# ============================================================== Construction des images Docker
# echo "$(printf '%*s' 120 | tr ' ' '=')"
# echo "Etape 1: Construction des images Docker"
# echo "$(printf '%*s' 120 | tr ' ' '=')"


# Arrêter et supprimer tous les conteneurs
#[ -n "$(docker ps -aq)" ] && docker stop $(docker ps -aq)
#[ -n "$(docker ps -aq)" ] && docker rm -f $(docker ps -aq)

# Supprimer toutes les images
#[ -n "$(docker images -aq)" ] && docker rmi -f $(docker images -aq)

# Supprimer tous les volumes inutilisés
#docker volume prune -f

# Nettoyer le cache de construction
#docker builder prune -af


# echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service preprocessing"
# docker compose -f docker-compose.yml build preprocess
# docker images docker-preprocess:latest

# echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service train"
# docker compose -f docker-compose.yml build train
# docker images docker-train:latest

# echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service predict"
# docker compose -f docker-compose.yml build predict
# docker images docker-predict:latest

# echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service test"
# docker compose -f docker-compose.yml build test
# docker images docker-test:latest

# echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service api"
# docker compose -f docker-compose.yml build api
# docker images docker-api:latest

# echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service mlflow"
# docker compose -f docker-compose.yml build mlflow
# docker images python:3.10-slim
# echo "$(printf '%*s' 120 | tr ' ' '=')"
# echo

# ============================================================== Arrêt des services Docker
# echo "$(printf '%*s' 120 | tr ' ' '=')"
# echo "Etape 2: Arrêt des images Docker"
# echo "$(printf '%*s' 120 | tr ' ' '=')"
#docker container prune -f
#docker container ps --all
#docker image prune -fa
# echo ""

# rm artifacts/*.pkl || true

# ============================================================== Redémarrage des services Docker
# echo "$(printf '%*s' 120 | tr ' ' '=')"
# echo "Etape 3: Redémarrage des services Docker"
# echo "$(printf '%*s' 120 | tr ' ' '=')"

# echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service mlflow"
# docker compose -f docker-compose.yml up -d mlflow
# docker ps -a --filter "name=mlflow"

#echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service preprocessing"
#docker compose -f docker-compose.yml up -d preprocess
#docker ps -a --filter "name=ml-preprocess"

# # echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service train"
# # docker compose --profile cpu -f docker-compose.yml up -d train
# # docker ps -a --filter "name=ml-train"

# # echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service predict"
# # docker compose --profile cpu -f docker-compose.yml up -d predict
# # docker ps -a --filter "name=ml-predict"

# echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service test"
# docker compose -f docker-compose.yml up -d test
# docker ps -a --filter "name=ml-test"

# echo "$(date '+%d/%m/%Y %H:%M:%S') $(printf '%*s' 60 | tr ' ' '-') service api"
# docker compose --profile cpu -f docker-compose.yml up -d api
# docker ps -a --filter "name=ml-api"


# echo
# echo
echo "$(printf '%*s' 120 | tr ' ' '=')"
echo "Déploiement terminé avec succès."
echo "$(printf '%*s' 120 | tr ' ' '=')"
