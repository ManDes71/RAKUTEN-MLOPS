"""
Configuration des fixtures pytest pour les tests du pipeline
"""
import pytest
import os


@pytest.fixture
def raw_path():
    """Chemin vers les données brutes"""
    return "/app/data/raw"


@pytest.fixture
def input_path():
    """Chemin vers les données d'entrée (alias de raw_path)"""
    return "/app/data/raw"


@pytest.fixture
def preprocessed_path():
    """Chemin vers les données prétraitées"""
    return "/app/data/preprocessed"


@pytest.fixture
def output_path():
    """Chemin vers les données de sortie (alias de preprocessed_path)"""
    return "/app/data/preprocessed"


@pytest.fixture
def data_path():
    """Chemin vers les données (alias de preprocessed_path)"""
    return "/app/data/preprocessed"


@pytest.fixture
def models_path():
    """Chemin vers les modèles"""
    return "/app/models"


@pytest.fixture
def model_path():
    """Chemin vers les modèles (alias de models_path)"""
    return "/app/models"


@pytest.fixture
def predictions_path():
    """Chemin vers les prédictions"""
    return "/app/predictions"
