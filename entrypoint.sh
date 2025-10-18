#!/bin/bash

# Crée les répertoires nécessaires et configure les permissions
mkdir -p /app/data/preprocessed
chmod -R 777 /app/data
chmod -R 777 /app/artifacts
chmod -R 777 /app/models

# Exécute la commande en tant qu'utilisateur appuser
exec gosu appuser "$@"