.PHONY: help build up down restart logs clean shell preprocess preprocess-bg predict predict-bg inference inference-bg train train-bg test test-bg api api-bg status build-preprocess build-train build-predict build-inference build-test build-api

# Variables
COMPOSE_FILE = docker-compose.yml
SERVICE_PREPROCESS = preprocess
SERVICE_TRAIN = train
SERVICE_TRAIN_GPU = traingpu
SERVICE_PREDICT = predict
SERVICE_INFERENCE = inference
SERVICE_TEST = test
SERVICE_API = api
SERVICE_DRIFT_MONITOR = drift-monitor
SERVICE_DRIFT_UI = drift-ui
SERVICE_AIRFLOW = airflow
# Couleurs pour l'affichage
GREEN = \033[0;32m
YELLOW = \033[0;33m
NC = \033[0m # No Color

# # Configuration des chemins
# LOGS_DIR = logs
# ARTIFACTS_DIR = artifacts
# MODELS_DIR = models
# DATA_PREPROCESSED_DIR = data/preprocessed
# PREDICTIONS_DIR = predictions

# configure_permissions:# Vérification et configuration des permissions
# 	@echo "🔧 Configuration des permissions..."
# 	sudo chown -R $$(id -u):$$(id -g) "$(LOGS_DIR)" "$(ARTIFACTS_DIR)" "$(MODELS_DIR)" "$(DATA_PREPROCESSED_DIR)" || \
# 		{ echo "❌ Impossible de configurer les permissions. Vérifiez les droits sudo."; exit 1; }


help: ## Affiche cette aide
	@echo "$(GREEN)Commandes disponibles :$(NC)"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(YELLOW)%-15s$(NC) %s\n", $$1, $$2}'

build: ## Construire toutes les images Docker
	@echo "$(GREEN)Construction de toutes les images Docker...$(NC)"
	docker compose --profile cpu --profile gpu -f $(COMPOSE_FILE) build

build-preprocess: ## Construire uniquement l'image de preprocess
	@echo "$(GREEN)Construction de l'image de preprocess...$(NC)"
	docker compose -f $(COMPOSE_FILE) build $(SERVICE_PREPROCESS)

build-train: ## Construire uniquement l'image de training
	@echo "$(GREEN)Construction de l'image de training...$(NC)"
	docker compose -f $(COMPOSE_FILE) build $(SERVICE_TRAIN)

build-predict: ## Construire uniquement l'image de prédiction
	@echo "$(GREEN)Construction de l'image de prédiction...$(NC)"
	docker compose -f $(COMPOSE_FILE) build $(SERVICE_PREDICT)

build-inference: ## Construire uniquement l'image d'inférence
	@echo "$(GREEN)Construction de l'image d'inférence...$(NC)"
	docker compose -f $(COMPOSE_FILE) build $(SERVICE_INFERENCE)

build-api: ## Construire uniquement l'image de l'API
	@echo "$(GREEN)Construction de l'image de l'API...$(NC)"
	docker compose -f $(COMPOSE_FILE) build $(SERVICE_API)

build-drift-monitor: ## Construire uniquement l'image de Drift Monitor
	@echo "$(GREEN)Construction de l'image de Drift Monitor...$(NC)"
	docker compose -f $(COMPOSE_FILE) build $(SERVICE_DRIFT_MONITOR)

build-drift-ui: ## Construire uniquement l'image de Drift UI
	@echo "$(GREEN)Construction de l'image de Drift UI...$(NC)"
	docker compose -f $(COMPOSE_FILE) build $(SERVICE_DRIFT_UI)

build-airflow: ## Construire uniquement l'image d'Airflow
	@echo "$(GREEN)Construction de l'image d'Airflow...$(NC)"
	docker compose -f $(COMPOSE_FILE) build $(SERVICE_AIRFLOW)

up: ## Construire et démarrer tous les services (sauf API) en mode CPU
	@echo "$(GREEN)Démarrage de tous les services (sauf API) en mode CPU...$(NC)"
	docker compose --profile cpu -f $(COMPOSE_FILE) up --build $(SERVICE_PREPROCESS) $(SERVICE_TRAIN) $(SERVICE_PREDICT) $(SERVICE_TEST)

preprocess: ## Lancer le preprocess (mode interactif)
	@echo "$(GREEN)Démarrage du preprocess...$(NC)"
	docker compose -f $(COMPOSE_FILE) up --build $(SERVICE_PREPROCESS)

preprocess-bg: ## Lancer le preprocess en arrière-plan
	@echo "$(GREEN)Démarrage du preprocess en arrière-plan...$(NC)"
	docker compose -f $(COMPOSE_FILE) up -d --build $(SERVICE_PREPROCESS)

train: ## Lancer l'entraînement CPU (mode interactif)
	@echo "$(GREEN)Vérification de l'infrastructure...$(NC)"
	@docker compose ps | grep -q "pushgateway.*Up" || { echo "$(YELLOW)⚠️  Pushgateway non démarré. Lancement de l'infrastructure de monitoring...$(NC)"; $(MAKE) monitoring; sleep 3; }
	@docker compose ps | grep -q "ml-api.*Up" || { echo "$(YELLOW)⚠️  API non démarrée. Lancement de l'API...$(NC)"; docker-compose up -d api; sleep 3; }
	@echo "$(GREEN)✓ Infrastructure prête$(NC)"
	@echo "$(GREEN)Démarrage de l'entraînement CPU...$(NC)"
	GIT_COMMIT=$$(git rev-parse HEAD) docker compose --profile cpu -f $(COMPOSE_FILE) up --build $(SERVICE_TRAIN)

train-bg: ## Lancer l'entraînement CPU en arrière-plan
	@echo "$(GREEN)Vérification de l'infrastructure...$(NC)"
	@docker compose ps | grep -q "pushgateway.*Up" || { echo "$(YELLOW)⚠️  Pushgateway non démarré. Lancement de l'infrastructure de monitoring...$(NC)"; $(MAKE) monitoring; sleep 3; }
	@docker compose ps | grep -q "ml-api.*Up" || { echo "$(YELLOW)⚠️  API non démarrée. Lancement de l'API...$(NC)"; docker-compose up -d api; sleep 3; }
	@echo "$(GREEN)✓ Infrastructure prête$(NC)"
	@echo "$(GREEN)Démarrage de l'entraînement CPU en arrière-plan...$(NC)"
	docker compose --profile cpu -f $(COMPOSE_FILE) up -d --build $(SERVICE_TRAIN)

predict: ## Lancer la prédiction (mode interactif)
	@echo "$(GREEN)Démarrage de la prédiction...$(NC)"
	docker compose --profile cpu -f $(COMPOSE_FILE) up --build $(SERVICE_PREDICT)

predict-bg: ## Lancer la prédiction en arrière-plan
	@echo "$(GREEN)Démarrage de la prédiction en arrière-plan...$(NC)"
	docker compose --profile cpu -f $(COMPOSE_FILE) up -d --build $(SERVICE_PREDICT)

predict-gpu: ## Lancer la prédiction GPU (mode interactif)
	@echo "$(GREEN)Démarrage de la prédiction GPU...$(NC)"
	docker compose --profile gpu -f $(COMPOSE_FILE) up --build $(SERVICE_PREDICT)

predict-gpu-bg: ## Lancer la prédiction GPU en arrière-plan
	@echo "$(GREEN)Démarrage de la prédiction GPU en arrière-plan...$(NC)"
	docker compose --profile gpu -f $(COMPOSE_FILE) up -d --build $(SERVICE_PREDICT)

inference: ## Lancer l'inférence (mode interactif)
	@echo "$(GREEN)Démarrage de l'inférence...$(NC)"
	docker compose --profile cpu -f $(COMPOSE_FILE) up --build $(SERVICE_INFERENCE)

inference-bg: ## Lancer l'inférence en arrière-plan
	@echo "$(GREEN)Démarrage de l'inférence en arrière-plan...$(NC)"
	docker compose --profile cpu -f $(COMPOSE_FILE) up -d --build $(SERVICE_INFERENCE)

test: ## Lancer les tests (mode interactif)
	@echo "$(GREEN)Démarrage des tests...$(NC)"
	docker compose -f $(COMPOSE_FILE) up --build $(SERVICE_TEST)

test-bg: ## Lancer les tests en arrière-plan
	@echo "$(GREEN)Démarrage des tests en arrière-plan...$(NC)"
	docker compose -f $(COMPOSE_FILE) up -d --build $(SERVICE_TEST)

api: ## Lancer l'API (mode interactif)
	@echo "$(GREEN)Démarrage de l'API...$(NC)"
	docker compose --profile cpu -f $(COMPOSE_FILE) up --build $(SERVICE_API)

api-bg: ## Lancer l'API en arrière-plan
	@echo "$(GREEN)Démarrage de l'API en arrière-plan...$(NC)"
	docker compose --profile cpu -f $(COMPOSE_FILE) up -d --build $(SERVICE_API)

train-gpu: ## Lancer l'entraînement GPU (mode interactif avec logs)
	@echo "$(GREEN)Vérification de l'infrastructure...$(NC)"
	@docker compose ps | grep -q "pushgateway.*Up" || { echo "$(YELLOW)⚠️  Pushgateway non démarré. Lancement de l'infrastructure de monitoring...$(NC)"; $(MAKE) monitoring; sleep 3; }
	@docker compose ps | grep -q "ml-api.*Up" || { echo "$(YELLOW)⚠️  API non démarrée. Lancement de l'API...$(NC)"; docker-compose up -d api; sleep 3; }
	@echo "$(GREEN)✓ Infrastructure prête$(NC)"
	@echo "$(GREEN)Démarrage de l'entraînement GPU...$(NC)"
	docker compose --profile gpu -f $(COMPOSE_FILE) up --build --attach $(SERVICE_TRAIN_GPU)

full-stack: ## Démarrer toute l'infrastructure (monitoring + API + Redis)
	@echo "$(GREEN)🚀 Démarrage de toute l'infrastructure...$(NC)"
	@$(MAKE) monitoring
	@sleep 2
	@echo "$(GREEN)Démarrage de l'API...$(NC)"
	@docker compose up -d api
	@sleep 2
	@echo "$(GREEN)Démarrage de Airflow...$(NC)"
	@docker compose up -d airflow
	@sleep 2
	@echo "$(GREEN)✓ Infrastructure complète démarrée !$(NC)"
	@echo "  - API: http://localhost:8000/docs"
	@echo "  - Grafana: http://localhost:3000 (User: Rakuten, Pass: Ml@ps)"
	@echo "  - Redis: localhost:6379"
	@echo "  - Prometheus: http://localhost:9090"
	@echo "  - Pushgateway: http://localhost:9091"
	@echo "  - MLflow: http://localhost:5000"

monitoring: ## Lancer l'infrastructure de monitoring (Prometheus, Grafana, Pushgateway, Redis)
	@echo "$(GREEN)Démarrage de l'infrastructure de monitoring...$(NC)"
	docker compose up -d redis mlflow prometheus pushgateway grafana node-exporter drift-ui
	@echo "$(GREEN)✓ Monitoring lancé !$(NC)"
	@echo "  - Grafana: http://localhost:3000 (User: Rakuten, Pass: Ml@ps)"
	@echo "  - Prometheus: http://localhost:9090"
	@echo "  - Pushgateway: http://localhost:9091"
	@echo "  - MLflow: http://localhost:5000"
	@echo "  - Redis: localhost:6379"
	@echo "  - Drift UI: http://localhost:8001"

monitoring-stop: ## Arrêter l'infrastructure de monitoring
	@echo "$(YELLOW)Arrêt de l'infrastructure de monitoring...$(NC)"
	docker compose stop mlflow prometheus pushgateway grafana node-exporter drift-ui

drift-report: ## Générer un rapport Evidently via le conteneur dédié
	@echo "$(GREEN)Génération du rapport Evidently...$(NC)"
	docker compose -f $(COMPOSE_FILE) run --rm $(SERVICE_DRIFT_MONITOR)

drift-ui: ## Lancer (ou redémarrer) l'UI Evidently
	@echo "$(GREEN)Démarrage de l'UI Evidently...$(NC)"
	docker compose -f $(COMPOSE_FILE) up -d $(SERVICE_DRIFT_UI)

airflow: ## Lancer Airflow (mode interactif)
	@echo "$(GREEN)Démarrage d'Airflow...$(NC)"
	docker compose -f $(COMPOSE_FILE) up -d $(SERVICE_AIRFLOW)

airflow-bg: ## Lancer Airflow en arrière-plan
	@echo "$(GREEN)Démarrage d'Airflow en arrière-plan...$(NC)"
	docker compose -f $(COMPOSE_FILE) up -d $(SERVICE_AIRFLOW)

train-gpu-bg: ## Lancer l'entraînement GPU en arrière-plan
	@echo "$(GREEN)Vérification de l'infrastructure...$(NC)"
	@docker-compose ps | grep -q "pushgateway.*Up" || { echo "$(YELLOW)⚠️  Pushgateway non démarré. Lancement de l'infrastructure de monitoring...$(NC)"; $(MAKE) monitoring; sleep 3; }
	@docker-compose ps | grep -q "ml-api.*Up" || { echo "$(YELLOW)⚠️  API non démarrée. Lancement de l'API...$(NC)"; docker-compose up -d api; sleep 3; }
	@echo "$(GREEN)✓ Infrastructure prête$(NC)"
	@echo "$(GREEN)Démarrage de l'entraînement GPU en arrière-plan...$(NC)"
	docker-compose --profile gpu -f $(COMPOSE_FILE) up -d --build $(SERVICE_TRAIN_GPU)

build-train-gpu: ## Construire uniquement l'image de training GPU
	@echo "$(GREEN)Construction de l'image de training GPU...$(NC)"
	docker compose --profile gpu -f $(COMPOSE_FILE) build $(SERVICE_TRAIN_GPU)

down: ## Arrêter et supprimer les conteneurs
	@echo "$(GREEN)Arrêt du service...$(NC)"
	docker compose -f $(COMPOSE_FILE) down

restart: down up ## Redémarrer tous les services

restart-preprocess: ## Redémarrer le service de preprocess
	@echo "$(GREEN)Redémarrage du service de preprocess...$(NC)"
	docker compose -f $(COMPOSE_FILE) restart $(SERVICE_PREPROCESS)

restart-train: ## Redémarrer le service de training
	@echo "$(GREEN)Redémarrage du service de training...$(NC)"
	docker compose -f $(COMPOSE_FILE) restart $(SERVICE_TRAIN)

restart-predict: ## Redémarrer le service de prédiction
	@echo "$(GREEN)Redémarrage du service de prédiction...$(NC)"
	docker compose -f $(COMPOSE_FILE) restart $(SERVICE_PREDICT)

restart-inference: ## Redémarrer le service d'inférence
	@echo "$(GREEN)Redémarrage du service d'inférence...$(NC)"
	docker compose -f $(COMPOSE_FILE) restart $(SERVICE_INFERENCE)

restart-test: ## Redémarrer le service de test
	@echo "$(GREEN)Redémarrage du service de tset...$(NC)"
	docker compose -f $(COMPOSE_FILE) restart $(SERVICE_TEST)

restart-api: ## Redémarrer le service de l'API
	@echo "$(GREEN)Redémarrage du service de l'API...$(NC)"
	docker compose -f $(COMPOSE_FILE) restart $(SERVICE_API)

logs: ## Afficher les logs de tous les services
	docker compose -f $(COMPOSE_FILE) logs -f

logs-preprocess: ## Afficher les logs du service de preprocess
	docker compose -f $(COMPOSE_FILE) logs -f $(SERVICE_PREPROCESS)

logs-train: ## Afficher les logs du service de training
	docker compose -f $(COMPOSE_FILE) logs -f $(SERVICE_TRAIN)

logs-predict: ## Afficher les logs du service de prédiction
	docker compose -f $(COMPOSE_FILE) logs -f $(SERVICE_PREDICT)

logs-inference: ## Afficher les logs du service d'inférence
	docker compose -f $(COMPOSE_FILE) logs -f $(SERVICE_INFERENCE)

logs-test: ## Afficher les logs du service de test
	docker compose -f $(COMPOSE_FILE) logs -f $(SERVICE_TEST)

logs-api: ## Afficher les logs du service de l'API
	docker compose -f $(COMPOSE_FILE) logs -f $(SERVICE_API)

logs-airflow: ## Afficher les logs du service de Airflow
	docker compose -f $(COMPOSE_FILE) logs -f $(SERVICE_AIRFLOW)

status: ## Afficher le statut des conteneurs
	docker compose -f $(COMPOSE_FILE) ps

shell: ## Ouvrir un shell dans le conteneur de prédiction
	docker compose -f $(COMPOSE_FILE) exec $(SERVICE_PREDICT) /bin/bash

shell-train: ## Ouvrir un shell dans le conteneur de training
	docker compose -f $(COMPOSE_FILE) exec $(SERVICE_TRAIN) /bin/bash

simulate-weeks: ## Générer les datasets hebdo simulés (drift)
	@echo "$(GREEN)Génération des semaines simulées (drift)...$(NC)"
	PYTHONPATH=. python scripts/manage_simulated_weeks.py generate

rotate-week: ## Copier localement la prochaine semaine simulée vers data/last-week
	@echo "$(GREEN)Rotation des semaines simulées → data/last-week...$(NC)"
	PYTHONPATH=. python scripts/manage_simulated_weeks.py rotate

clean: ## Arrêter et supprimer conteneurs, volumes et images
	@echo "$(GREEN)Nettoyage complet...$(NC)"
	docker compose -f $(COMPOSE_FILE) down -v --rmi local
	@echo "$(GREEN)Nettoyage terminé !$(NC)"

clean-data: ## Nettoyer les fichiers de données générés
	@echo "$(YELLOW)Attention: suppression des données dans ./data, ./artifacts$(NC)"
	@read -p "Êtes-vous sûr ? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		rm -rf ./data/* ./artifacts/*; \
		echo "$(GREEN)Données nettoyées !$(NC)"; \
	fi

rebuild: clean build ## Reconstruire l'image de zéro

prune: ## Nettoyer les ressources Docker inutilisées
	@echo "$(GREEN)Nettoyage des ressources Docker...$(NC)"
	docker system prune -f
	docker volume prune -f

worker: ## Lancer le worker d'entraînement (écoute Redis, lance make train-gpu)
	@echo "$(GREEN)Démarrage du training worker...$(NC)"
	@echo "$(YELLOW)⚠️  Le worker doit tourner sur le HOST (pas dans un container)$(NC)"
	@echo "$(YELLOW)⚠️  Assurez-vous que Redis est démarré : make monitoring$(NC)"
	@python3 scripts/training_worker.py

worker-deps: ## Installer les dépendances Python pour le worker
	@echo "$(GREEN)Installation des dépendances du worker...$(NC)"
	pip install redis==5.0.1
