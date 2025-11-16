"""
Module pour collecter et pusher les métriques d'entraînement vers Pushgateway
"""
import os
import time
import logging
from prometheus_client import CollectorRegistry, Gauge, Counter, push_to_gateway

logger = logging.getLogger(__name__)

# URL du Pushgateway (depuis docker-compose network)
PUSHGATEWAY_URL = os.environ.get('PUSHGATEWAY_URL', 'pushgateway:9091')


class TrainingMetrics:
    """Classe pour gérer les métriques d'entraînement ML"""
    
    def __init__(self, job_name='ml_training'):
        """
        Initialise le registre de métriques
        
        Args:
            job_name: Nom du job pour Pushgateway
        """
        self.job_name = job_name
        self.registry = CollectorRegistry()
        
        # Métriques de durée
        self.training_duration = Gauge(
            'ml_training_duration_seconds',
            'Duration of model training in seconds',
            ['model_type', 'stage'],
            registry=self.registry
        )
        
        # Métriques de performance
        self.training_accuracy = Gauge(
            'ml_training_final_accuracy',
            'Final training accuracy',
            ['model_type', 'dataset'],
            registry=self.registry
        )
        
        self.training_loss = Gauge(
            'ml_training_final_loss',
            'Final training loss',
            ['model_type', 'dataset'],
            registry=self.registry
        )
        
        # Métriques de validation
        self.validation_accuracy = Gauge(
            'ml_validation_final_accuracy',
            'Final validation accuracy',
            ['model_type'],
            registry=self.registry
        )
        
        self.validation_loss = Gauge(
            'ml_validation_final_loss',
            'Final validation loss',
            ['model_type'],
            registry=self.registry
        )
        
        # Métriques de dataset
        self.dataset_size = Gauge(
            'ml_dataset_size_total',
            'Number of samples in dataset',
            ['split', 'model_type'],
            registry=self.registry
        )
        
        # Métriques d'epochs
        self.epochs_completed = Gauge(
            'ml_epochs_completed_total',
            'Total number of epochs completed',
            ['model_type'],
            registry=self.registry
        )
        
        # Métriques de statut
        self.training_success = Gauge(
            'ml_training_success',
            'Training success status (1=success, 0=failure)',
            ['model_type', 'stage'],
            registry=self.registry
        )
        
        # Timestamp du dernier entraînement
        self.last_training_timestamp = Gauge(
            'ml_last_training_timestamp_seconds',
            'Timestamp of last training completion',
            ['model_type'],
            registry=self.registry
        )
        
        # Indicateur d'entraînement en cours
        self.training_in_progress = Gauge(
            'ml_training_in_progress',
            'Whether training is currently in progress (1=in progress, 0=idle)',
            ['model_type'],
            registry=self.registry
        )
        
        # Progression de l'entraînement (0-100%)
        self.training_progress = Gauge(
            'ml_training_progress_percent',
            'Training progress percentage (0-100)',
            registry=self.registry
        )
        
        # Étape actuelle de l'entraînement
        self.training_stage = Gauge(
            'ml_training_stage',
            'Current training stage (0=idle, 1=loading, 2=lstm, 3=mobilenetv2, 4=concatenate, 5=complete)',
            registry=self.registry
        )
        
        logger.info(f"TrainingMetrics initialized for job: {job_name}")
    
    def record_training_start(self, model_type, train_size, val_size):
        """
        Enregistre le début de l'entraînement
        
        Args:
            model_type: Type de modèle (lstm, vgg16, concatenate)
            train_size: Taille du dataset d'entraînement
            val_size: Taille du dataset de validation
        """
        self.dataset_size.labels(split='train', model_type=model_type).set(train_size)
        self.dataset_size.labels(split='val', model_type=model_type).set(val_size)
        self.training_in_progress.labels(model_type=model_type).set(1)  # Marquer comme en cours
        logger.info(f"Training started for {model_type}: train={train_size}, val={val_size}")
    
    def record_training_metrics(self, model_type, history, duration):
        """
        Enregistre les métriques après l'entraînement
        
        Args:
            model_type: Type de modèle (lstm, vgg16, concatenate)
            history: Objet history de Keras contenant l'historique d'entraînement
            duration: Durée de l'entraînement en secondes
        """
        try:
            # Récupérer les métriques finales (dernière epoch)
            final_train_acc = history.history.get('accuracy', [0])[-1]
            final_train_loss = history.history.get('loss', [0])[-1]
            final_val_acc = history.history.get('val_accuracy', [0])[-1]
            final_val_loss = history.history.get('val_loss', [0])[-1]
            
            # Nombre d'epochs
            num_epochs = len(history.history.get('loss', []))
            
            # Enregistrer les métriques
            self.training_duration.labels(model_type=model_type, stage='training').set(duration)
            self.training_accuracy.labels(model_type=model_type, dataset='train').set(final_train_acc)
            self.training_loss.labels(model_type=model_type, dataset='train').set(final_train_loss)
            self.validation_accuracy.labels(model_type=model_type).set(final_val_acc)
            self.validation_loss.labels(model_type=model_type).set(final_val_loss)
            self.epochs_completed.labels(model_type=model_type).set(num_epochs)
            self.training_success.labels(model_type=model_type, stage='training').set(1)
            self.last_training_timestamp.labels(model_type=model_type).set(time.time())
            self.training_in_progress.labels(model_type=model_type).set(0)  # Marquer comme terminé
            
            logger.info(f"Metrics recorded for {model_type}: "
                       f"val_acc={final_val_acc:.4f}, val_loss={final_val_loss:.4f}, "
                       f"duration={duration:.2f}s, epochs={num_epochs}")
            
        except Exception as e:
            logger.error(f"Error recording metrics for {model_type}: {e}")
            self.training_success.labels(model_type=model_type, stage='training').set(0)
    
    def record_training_failure(self, model_type, stage='training'):
        """
        Enregistre un échec d'entraînement
        
        Args:
            model_type: Type de modèle
            stage: Étape qui a échoué
        """
        self.training_success.labels(model_type=model_type, stage=stage).set(0)
        self.training_in_progress.labels(model_type=model_type).set(0)  # Marquer comme terminé (échec)
        logger.error(f"Training failure recorded for {model_type} at stage {stage}")
    
    def push_metrics(self):
        """Pousse les métriques vers Pushgateway"""
        try:
            push_to_gateway(PUSHGATEWAY_URL, job=self.job_name, registry=self.registry)
            logger.info(f"Metrics pushed to Pushgateway at {PUSHGATEWAY_URL}")
        except Exception as e:
            logger.error(f"Failed to push metrics to Pushgateway: {e}")
            raise
    
    def get_validation_accuracy(self, model_type):
        """
        Récupère la dernière accuracy de validation enregistrée pour un modèle
        
        Args:
            model_type: Type de modèle (lstm, mobilenetv2, concatenate)
            
        Returns:
            float: Dernière accuracy de validation, ou 0 si non disponible
        """
        try:
            # Récupérer la métrique depuis le registre Prometheus
            for metric in self.registry.collect():
                if metric.name == 'ml_validation_final_accuracy':
                    for sample in metric.samples:
                        if sample.labels.get('model_type') == model_type:
                            return sample.value
            return 0.0
        except Exception as e:
            logger.error(f"Error retrieving validation accuracy for {model_type}: {e}")
            return 0.0
    
    def get_validation_loss(self, model_type):
        """
        Récupère la dernière loss de validation enregistrée pour un modèle
        
        Args:
            model_type: Type de modèle (lstm, mobilenetv2, concatenate)
            
        Returns:
            float: Dernière loss de validation, ou 0 si non disponible
        """
        try:
            for metric in self.registry.collect():
                if metric.name == 'ml_validation_final_loss':
                    for sample in metric.samples:
                        if sample.labels.get('model_type') == model_type:
                            return sample.value
            return 0.0
        except Exception as e:
            logger.error(f"Error retrieving validation loss for {model_type}: {e}")
            return 0.0
    
    def update_progress(self, stage, progress_percent):
        """
        Met à jour la progression de l'entraînement
        
        Args:
            stage: Étape actuelle (0=idle, 1=loading, 2=lstm, 3=mobilenetv2, 4=concatenate, 5=complete)
            progress_percent: Pourcentage de progression (0-100)
        """
        self.training_stage.set(stage)
        self.training_progress.set(progress_percent)
        logger.info(f"Training progress: stage={stage}, progress={progress_percent}%")
    
    def record_and_push(self, model_type, history, duration, train_size=None, val_size=None):
        """
        Méthode combinée pour enregistrer et pusher les métriques
        
        Args:
            model_type: Type de modèle
            history: Historique Keras
            duration: Durée en secondes
            train_size: Taille optionnelle du dataset train
            val_size: Taille optionnelle du dataset validation
        """
        if train_size and val_size:
            self.record_training_start(model_type, train_size, val_size)
        
        self.record_training_metrics(model_type, history, duration)
        self.push_metrics()
