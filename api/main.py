from fastapi import Request, HTTPException


from fastapi import Form, Query
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request, Security
from fastapi.security import APIKeyHeader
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
import tensorflow as tf
import subprocess
from tensorflow.keras.applications.vgg16 import preprocess_input
from datetime import datetime

# Import des modules de votre pipeline
from src.models.model_loader import ModelLoader

from src.features.build_features import TextPreprocessor, ImagePreprocessor

# Redis
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None

# Chargement automatique du .env si présent (pour usage local)
try:
    from dotenv import load_dotenv
    dotenv_loaded = load_dotenv()
    if dotenv_loaded:
        print("[.env] Variables d'environnement chargées depuis .env")
    else:
        print("[.env] Aucun fichier .env trouvé ou déjà chargé.")
except ImportError:
    print("[.env] python-dotenv non installé : les variables .env ne seront pas chargées automatiquement.")    

print('API_KEY (os.getenv):', os.getenv('API_KEY'))
"""
docker compose up -d api
http://localhost:8000/docs

predict text : {
  "text": "un ours en peluche pour enfant",
  "preprocess": true
}


Exacompta Boîte De 24 Onglets Alphabétiques À Fenêtre 36mm De Largeur Noir,Exacompta Boîte de 24 onglets alphabétiques à fenêtre 
image_1005548636_product_412929908.jpg
"""

# Configuration des logs
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
MODELS_DIR = os.getenv("MODELS_DIR", "models")
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))

# Redis client global
redis_client = None


# Security scheme pour Swagger UI (APIKey dans header)
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)

app = FastAPI(
    title="E-Commerce Classification API",
    description="API d'inférence pour la classification e-commerce",
    version="1.0.0",
    swagger_ui_init_oauth=None,
    openapi_tags=None,
    docs_url="/docs",
    redoc_url=None,
    openapi_url="/openapi.json",
    dependencies=[Security(api_key_header)]
)



def get_git_commit_light(repo_path: str = None) -> str:
    """Lightweight method to get the current git commit SHA.

    Order:
    1. Environment variable `GIT_COMMIT`
    2. `git rev-parse HEAD` via subprocess
    3. read `.git/HEAD` and resolve ref
    Returns 'unknown' if not found.
    """
    # 1) env override
    env_val = os.getenv("GIT_COMMIT")
    if env_val:
        return env_val.strip()

    # 0) repo_path: priorité paramètre, sinon variable d'env, sinon fallback
    if repo_path is None:
        repo_path = os.getenv("REPO_PATH", "/app")

    git_dir = Path(repo_path) / ".git"

    # 2) git binary
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_path, stderr=subprocess.DEVNULL)
        return out.decode("ascii").strip()
    except Exception:
        pass

    # 3) read .git/HEAD
    try:
        head_file = git_dir / "HEAD"
        if head_file.exists():
            content = head_file.read_text().strip()
            if content.startswith("ref: "):
                ref_path = content.split(" ", 1)[1]
                ref_file = git_dir / ref_path
                if ref_file.exists():
                    return ref_file.read_text().strip()
                packed = git_dir / "packed-refs"
                if packed.exists():
                    for line in packed.read_text().splitlines():
                        line = line.strip()
                        if not line or line.startswith("#"):
                            continue
                        if " " in line:
                            sha, ref = line.split(" ", 1)
                            if ref == ref_path:
                                return sha.strip()
            else:
                if len(content) >= 7:
                    return content.strip()
    except Exception:
        pass

    return "unknown"


# Clé API à charger depuis une variable d'environnement (ou fallback)
API_KEY = os.getenv("API_KEY", "votre_cle_secrete")
if API_KEY == "votre_cle_secrete":
    logger.warning("⚠️  API_KEY non trouvée dans l'environnement, valeur par défaut utilisée !")
else:
    logger.info(f"🔑 API_KEY chargée depuis l'environnement : {API_KEY}")

# Middleware global pour vérifier la clé API sur toutes les routes sauf /docs et /openapi.json

@app.middleware("http")
async def check_api_key(request: Request, call_next):
    # Autoriser la doc, openapi et /health sans clé
    if (
        request.url.path.startswith("/docs")
        or request.url.path.startswith("/openapi.json")
        or request.url.path == "/health"
    ):
        return await call_next(request)
    api_key = request.headers.get("x-api-key")
    if api_key != API_KEY:
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})
    return await call_next(request)


@app.get("/git/commit")
def api_git_commit(repo_path: Optional[str] = Query(None, description="Chemin du dépôt git (optionnel, debug)", alias="repo_path")):
    """Return the current git commit SHA as JSON.
    - Utilise le paramètre de requête ?repo_path=... si fourni
    - Sinon REPO_PATH (variable d'env)
    - Sinon /app (fallback)
    """
    sha = get_git_commit_light(repo_path=repo_path)
    return {"git_commit": sha}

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
    global model_loader, text_preprocessor, image_preprocessor, redis_client
     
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
        
        # Connexion à Redis (optionnelle)
        if REDIS_AVAILABLE:
            try:
                redis_client = redis.Redis(
                    host=REDIS_HOST,
                    port=REDIS_PORT,
                    decode_responses=True,
                    socket_connect_timeout=5
                )
                redis_client.ping()
                logger.info(f"✓ Redis connecté ({REDIS_HOST}:{REDIS_PORT})")
            except Exception as e:
                logger.warning(f"⚠️  Redis non disponible: {e}")
                redis_client = None
        else:
            logger.warning("⚠️  Module redis non installé, fonctionnalité de queue désactivée")
        
    except Exception as e:
        logger.error(f"Erreur lors du chargement des modèles: {str(e)}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    # Fermeture de Redis
    if redis_client:
        try:
            redis_client.close()
            logger.info("Redis connection closed")
        except Exception as e:
            logger.error(f"Error closing Redis: {e}")
    logger.info("Shutdown: libération des ressources.")      

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Endpoint de santé"""
    return HealthResponse(
        status="healthy" if model_loader and model_loader.is_loaded() else "unhealthy",
        model_loaded=model_loader.is_loaded() if model_loader else False,
        version="1.0.0"
    )


# ----------------- Experiments endpoints -----------------
class ExperienceItem(BaseModel):
    date: Optional[str]
    git_commit: Optional[str]
    experience_id: Optional[str]
    accuracy_lstm: Optional[float] = None
    accuracy_conv: Optional[float] = None
    accuracy_concat: Optional[float] = None
    epochs: Optional[int] = None
    batch_size: Optional[int] = None


class DeployRequest(BaseModel):
    action: Optional[str] = "git"  # 'git' or 'webhook'
    webhook_url: Optional[str] = None
    dry_run: Optional[bool] = True


class DeployResponse(BaseModel):
    command: Optional[str] = None
    webhook_status: Optional[int] = None
    webhook_response: Optional[Dict[str, Any]] = None
    message: Optional[str] = None


def _load_experiences_file() -> list:
    path = Path(ARTIFACTS_DIR) / "experiences.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
        if isinstance(data, list):
            return data
        return []
    except Exception as e:
        logger.error(f"Failed to read experiences.json: {e}")
        return []


@app.get("/experiences", response_model=List[ExperienceItem])
async def list_experiences(limit: Optional[int] = 100):
    """Retourne la liste des expériences enregistrées (triée par date desc)."""
    data = await asyncio.to_thread(_load_experiences_file)
    # Try to sort by date if available
    try:
        data_sorted = sorted(data, key=lambda x: x.get("date") or "", reverse=True)
    except Exception:
        data_sorted = data
    if limit is not None:
        data_sorted = data_sorted[: int(limit)]
    return data_sorted


@app.get("/experiences/{experience_id}", response_model=ExperienceItem)
async def get_experience(experience_id: str):
    """Retourne le détail d'une expérience par `experience_id`."""
    data = await asyncio.to_thread(_load_experiences_file)
    for item in data:
        if item.get("experience_id") == experience_id:
            return item
    raise HTTPException(status_code=404, detail="Experience not found")


@app.post("/experiences/{experience_id}/deploy", response_model=DeployResponse)
async def deploy_experience(experience_id: str, body: DeployRequest):
    """Return a git command to checkout the commit for the experience or trigger a webhook.

    - action: 'git' (default) returns a command string to checkout the commit.
    - action: 'webhook' sends a POST to `webhook_url` with `{experience_id, git_commit}` payload.
    """
    data = await asyncio.to_thread(_load_experiences_file)
    item = None
    for it in data:
        if it.get("experience_id") == experience_id:
            item = it
            break
    if not item:
        raise HTTPException(status_code=404, detail="Experience not found")

    git_commit = item.get("git_commit")
    if not git_commit:
        raise HTTPException(status_code=400, detail="No git_commit recorded for this experience")

    # Prepare a safe git command suggestion (dry-run default)
    git_cmd = f"git fetch --all && git checkout {git_commit}"

    if body.action is None or body.action == "git":
        msg = "Dry-run: command provided. Execute on your deploy host to checkout the commit."
        if body.dry_run is False:
            msg = "Command provided; dry_run disabled. Execute on deploy host."
        return DeployResponse(command=git_cmd, message=msg)

    if body.action == "webhook":
        if not body.webhook_url:
            raise HTTPException(status_code=400, detail="webhook_url is required for action=webhook")

        payload = {"experience_id": experience_id, "git_commit": git_commit}
        try:
            # Use stdlib to avoid adding external deps
            import urllib.request as _ur
            import json as _json

            req = _ur.Request(body.webhook_url, data=_json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            with _ur.urlopen(req, timeout=15) as resp:
                resp_body = resp.read().decode(errors="ignore")
                status = resp.getcode()
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Webhook request failed: {e}")

        return DeployResponse(command=git_cmd, webhook_status=status, webhook_response={"body": resp_body}, message="Webhook delivered")

    raise HTTPException(status_code=400, detail="Unsupported action")

@app.post("/predict/text", response_model=PredictionResponse)
async def predict_text(
    text: str = Form(...),
    preprocess: bool = Form(True)
):
    """Prédiction sur texte uniquement"""
    if not model_loader or not model_loader.is_loaded():
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    
    try:
        import time
        start_time = time.time()
        
        # Preprocessing du texte
        if preprocess:
            processed_text = await asyncio.to_thread(
                text_preprocessor.preprocess_text, 
                text
            )
        else:
            processed_text = text
        
        # Prédiction
        prediction, probabilities = await asyncio.to_thread(
            model_loader.predict_text,
            processed_text
        )
        
        processing_time = time.time() - start_time
        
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
   

    # Fallback local si ta classe ne définit pas preprocess_image
    def _fallback(pil):
        
        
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


# ==================== TRAINING MANAGEMENT ENDPOINTS ====================

class TrainingRequest(BaseModel):
    args: Optional[str] = "all"  # all, text, image, concatenate, allButImage
    priority: Optional[int] = 0

@app.post("/train/start")
async def start_training(request: TrainingRequest = None):
    """
    Démarre un entraînement en l'ajoutant à la queue Redis
    
    Body (optionnel):
        - args: "all", "text", "image", "concatenate", "allButImage" (défaut: "all")
        - priority: niveau de priorité (défaut: 0, plus élevé = plus prioritaire)
    
    Returns:
        - status: "queued" ou "already_running" ou "error"
        - position: position dans la queue
        - message: message descriptif
    """
    if not redis_client:
        raise HTTPException(
            status_code=503, 
            detail="Redis non disponible. Utilisez 'make train-gpu' directement."
        )
    
    try:
        # Vérifier si un entraînement est déjà en cours
        status = await get_training_status()
        if status.get("status") == "running":
            return {
                "status": "already_running",
                "message": "Un entraînement est déjà en cours",
                "current_training": status
            }
        
        # Préparer le job
        if request is None:
            request = TrainingRequest()
        
        job_data = {
            "timestamp": datetime.now().isoformat(),
            "args": request.args,
            "priority": request.priority,
            "requested_by": "api"
        }
        
        # Ajouter à la queue Redis
        queue_key = "training_queue"
        redis_client.lpush(queue_key, json.dumps(job_data))
        
        # Récupérer la position dans la queue
        queue_length = redis_client.llen(queue_key)
        
        logger.info(f"🚀 Training job queued: args={request.args}, priority={request.priority}")
        
        return {
            "status": "queued",
            "message": f"Entraînement ajouté à la queue (position {queue_length})",
            "job": job_data,
            "queue_position": queue_length,
            "queue_length": queue_length
        }
        
    except Exception as e:
        logger.error(f"Failed to queue training job: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'ajout à la queue: {str(e)}")


@app.get("/train/queue")
async def get_training_queue():
    """
    Récupère l'état de la queue d'entraînement
    
    Returns:
        - queue_length: nombre de jobs en attente
        - jobs: liste des jobs dans la queue
    """
    if not redis_client:
        raise HTTPException(
            status_code=503,
            detail="Redis non disponible"
        )
    
    try:
        queue_key = "training_queue"
        queue_length = redis_client.llen(queue_key)
        
        # Récupérer tous les jobs (max 100)
        jobs_raw = redis_client.lrange(queue_key, 0, 99)
        jobs = [json.loads(job) for job in jobs_raw]
        
        return {
            "queue_length": queue_length,
            "jobs": jobs,
            "redis_connected": True
        }
        
    except Exception as e:
        logger.error(f"Failed to get queue status: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur de lecture de la queue: {str(e)}")


@app.get("/train/status")
async def get_training_status():
    """
    Récupère le statut actuel de l'entraînement
    
    Returns:
        - status: "running", "completed", "failed", "unknown"
        - timestamp: ISO timestamp de la dernière mise à jour
        - metrics: métriques d'entraînement si disponibles
    """
    status_file = Path(ARTIFACTS_DIR) / "training_status.json"
    
    if not status_file.exists():
        return {
            "status": "unknown",
            "message": "Aucun entraînement détecté",
            "timestamp": None,
            "metrics": {}
        }
    
    try:
        data = json.loads(status_file.read_text())
        return data
    except Exception as e:
        logger.error(f"Failed to read training status: {e}")
        raise HTTPException(status_code=500, detail="Erreur de lecture du statut")


@app.post("/webhooks/training-complete")
async def training_complete_webhook(data: dict):
    """
    Webhook appelé par le pipeline d'entraînement à la fin de l'exécution
    
    Body:
        - status: "completed" ou "failed"
        - timestamp: ISO timestamp
        - metrics: dictionnaire de métriques (optionnel)
    """
    logger.info(f"📢 Training webhook received: status={data.get('status')}")
    logger.info(f"   Metrics: {data.get('metrics', {})}")
    
    # Ici vous pouvez ajouter d'autres actions :
    # - Envoyer un email
    # - Notifier d'autres services
    # - Mettre à jour une base de données
    # - Déclencher des actions post-training
    
    status = data.get("status")
    metrics_data = data.get("metrics", {})
    
    if status == "completed":
        logger.info("🎉 Training completed successfully!")
        if "lstm_accuracy" in metrics_data:
            logger.info(f"   LSTM Accuracy: {metrics_data['lstm_accuracy']:.2%}")
        if "mobilenetv2_accuracy" in metrics_data:
            logger.info(f"   MobileNetV2 Accuracy: {metrics_data['mobilenetv2_accuracy']:.2%}")
        if "total_duration" in metrics_data:
            logger.info(f"   Total Duration: {metrics_data['total_duration']:.1f}s")
    elif status == "failed":
        logger.error("❌ Training failed!")
        if "error" in data:
            logger.error(f"   Error: {data['error']}")
    
    return {"status": "acknowledged", "message": "Webhook processed successfully"}


# ==================== END TRAINING MONITORING ENDPOINTS ====================


if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host=API_HOST,
        port=API_PORT,
        workers=1,  
        log_level="info"
    )
