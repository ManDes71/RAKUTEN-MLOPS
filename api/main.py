from fastapi import Form
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
from typing import List, Optional, Dict, Any
import time
import uvicorn
import os
import logging
import json
import numpy as np
from PIL import Image
import io
import base64
import asyncio
from pathlib import Path
# Ajouts pour tracker les prédictions
import mlflow.pyfunc

# Import des modules de votre pipeline
from src.models.model_loader import ModelLoader

from src.features.build_features import TextPreprocessor, ImagePreprocessor


"""
docker compose up -d api
http://localhost:8000/docs

"""

# Configuration des logs
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration MLflow
mlflow.set_tracking_uri("http://mlflow:5000")

# Configuration
MODELS_DIR = os.getenv("MODELS_DIR", "models")
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

app = FastAPI(
    title="E-Commerce Classification API",
    description="API d'inférence pour la classification e-commerce",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------- Middleware global (ex: timing) ----------
@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        resp = await call_next(request)
        return resp
    finally:
        duration = time.perf_counter() - t0
        if "resp" in locals():
            resp.headers["X-Process-Time"] = f"{duration:.3f}s"

# --------- Exception handlers ----------
@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        {"error": "Payload invalide", "details": exc.errors()}, status_code=422
    )

@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error")
    return JSONResponse({"error": "Erreur interne"}, status_code=500)
    
@app.exception_handler(HTTPException)
async def http_exc_handler(request, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)    


# Models globaux chargés au démarrage
model_loader = None
text_preprocessor = None
image_preprocessor = None

# Schémas Pydantic
class TextPredictionRequest(BaseModel):
    text: str
    preprocess: bool = True


class MultimodalPredictionRequest(BaseModel):
    text: Optional[str] = None
    image_base64: Optional[str] = None
    preprocess: bool = True

class PredictionResponse(BaseModel):
    prediction: Any
    confidence: float
    probabilities: Dict[str, float]
    processing_time: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str

@app.on_event("startup")
async def startup_event():
    """Chargement des modèles au démarrage de l'API"""
    global model_loader, text_preprocessor, image_preprocessor
     
    try:
        logger.info("Chargement des modèles...")
        
        # Initialisation des preprocesseurs
        text_preprocessor = TextPreprocessor(
           # artifacts_dir=ARTIFACTS_DIR
        )
        image_preprocessor = ImagePreprocessor()
        
        # Chargement du modèle principal
        model_loader = ModelLoader(models_dir=MODELS_DIR)
        await asyncio.to_thread(model_loader.load_latest_model)
        
        logger.info("Modèles chargés avec succès")
        
    except Exception as e:
        logger.error(f"Erreur lors du chargement des modèles: {str(e)}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    # si tu dois fermer des pools/handlers, fais-le ici
    logger.info("Shutdown: libération des ressources.")      

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Endpoint de santé"""
    return HealthResponse(
        status="healthy" if model_loader and model_loader.is_loaded() else "unhealthy",
        model_loaded=model_loader.is_loaded() if model_loader else False,
        version="1.0.0"
    )

@app.post("/predict/text", response_model=PredictionResponse)
async def predict_text(request: TextPredictionRequest):
    """Prédiction sur texte uniquement"""
    if not model_loader or not model_loader.is_loaded():
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    
    try:
        import time
        start_time = time.time()
        
        with mlflow.start_run(run_name="prediction", nested=True):
            mlflow.log_params({
                "prediction_type": "text_only",
                "preprocess": request.preprocess
            })
            # Preprocessing du texte
            if request.preprocess:
                processed_text = await asyncio.to_thread(
                    text_preprocessor.preprocess_text, 
                    request.text
                )
            else:
                processed_text = request.text
            
            # Prédiction
            prediction, probabilities = await asyncio.to_thread(
                model_loader.predict_text,
                processed_text
            )
            
            processing_time = time.time() - start_time

            # Logger les métriques de prédiction
            mlflow.log_metrics({
                "confidence": float(np.max(probabilities)),
                "processing_time": processing_time
            })
            # Logger le texte d'entrée (attention à la privacy)
            mlflow.log_text(request.text[:100], "input_sample.txt")
            
            return PredictionResponse(
                prediction=prediction,
                confidence=float(np.max(probabilities)),
                probabilities={str(i): float(prob) for i, prob in enumerate(probabilities)},
                processing_time=processing_time
            )
        
    except Exception as e:
        logger.error(f"Erreur lors de la prédiction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction: {str(e)}")



@app.post("/predict/image", response_model=PredictionResponse)
async def predict_image(
    image: UploadFile = File(...)
):
    """Prédiction sur image uploadée"""
    if not model_loader or not model_loader.is_loaded():
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    
    try:
        import time
        start_time = time.time()
        
        # Validation du type de fichier
        if not image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Le fichier doit être une image")
        
        # Lecture de l'image
        image_data = await image.read()
        pil_image = Image.open(io.BytesIO(image_data))
        
        # Preprocessing (toujours True par défaut)
        processed_image = await _preprocess_pil_image(pil_image)
        
        # Prédiction
        prediction, probabilities = await asyncio.to_thread(
            model_loader.predict_image,
            processed_image
        )
        
        processing_time = time.time() - start_time
        
        return PredictionResponse(
            prediction=prediction,
            confidence=float(np.max(probabilities)),
            probabilities={str(i): float(prob) for i, prob in enumerate(probabilities)},
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Erreur lors de la prédiction image: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction image: {str(e)}")

async def _preprocess_pil_image(pil_image):
    """Prépare l'image pour VGG16. Utilise image_preprocessor.preprocess_image si dispo,
    sinon applique un fallback local (resize 224x224 + preprocess_input)."""
    import numpy as np
    

    # Fallback local si ta classe ne définit pas preprocess_image
    def _fallback(pil):
        import numpy as np
        import tensorflow as tf
        from tensorflow.keras.applications.vgg16 import preprocess_input
        arr = np.array(pil)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        arr = tf.image.resize(arr, (224, 224)).numpy().astype("float32")
        return preprocess_input(arr)

    return await asyncio.to_thread(_fallback, pil_image)



# Nouvelle route : /predict/multimodal-simple
@app.post("/predict/multimodal-simple", response_model=PredictionResponse)
async def predict_multimodal_simple(
    text: str = Form(...),
    image: UploadFile = File(...)
):
    """Prédiction multimodale simple : texte (comme /predict/text) + image (comme /predict/image)"""
    if not model_loader or not model_loader.is_loaded():
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    import time, io
    from PIL import Image

    start_time = time.time()

    # Prétraitement du texte (toujours True)
    processed_text = await asyncio.to_thread(text_preprocessor.preprocess_text, text)

    # Prétraitement de l'image (toujours True)
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier doit être une image (content-type)")
    image_data = await image.read()
    try:
        pil_image = Image.open(io.BytesIO(image_data))
    except Exception:
        raise HTTPException(status_code=400, detail="Fichier image illisible")
    processed_image = await _preprocess_pil_image(pil_image)

    # Prédiction multimodale
    prediction, probabilities = await asyncio.to_thread(
        model_loader.predict_multimodal,
        processed_text,
        processed_image
    )

    processing_time = time.time() - start_time
    return PredictionResponse(
        prediction=prediction,
        confidence=float(np.max(probabilities)),
        probabilities={str(i): float(p) for i, p in enumerate(probabilities)},
        processing_time=processing_time
    )

@app.get("/models/info")
async def get_model_info():
    """Informations sur le modèle chargé"""
    if not model_loader or not model_loader.is_loaded():
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    
    return await asyncio.to_thread(model_loader.get_model_info)



if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host=API_HOST,
        port=API_PORT,
        workers=1,  
        log_level="info"
    )
