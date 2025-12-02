"""Module de monitoring avec Prometheus"""
try:
    from .metrics import TrainingMetrics  # noqa: F401
except Exception:
    TrainingMetrics = None

__all__ = ['TrainingMetrics']
