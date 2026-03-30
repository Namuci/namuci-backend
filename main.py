"""
StudyX AI Backend Server

Multi-model AI inference server supporting:
- DeepSeek (Extended Thinking)
- Gemma Vision
- Llama
- Qwen
- Kimi
- ShieldGemma

Deployed on Render with streaming support and production-ready configuration.
"""

import os
import logging
from typing import Optional, List, Dict, Generator
from contextlib import asynccontextmanager
from enum import Enum

from fastapi import FastAPI, HTTPException, Header, BackgroundTasks
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# Import all AI model clients
from ai_models.deepseek import DeepSeekClient
from ai_models.gemma_vision import GemmaVisionClient
from ai_models.llama import LlamaClient
from ai_models.qwen import QwenClient
from ai_models.kimi import KimiClient
from ai_models.shieldgemma import ShieldGemmaClient


# ============================================================================
# Configuration & Setup
# ============================================================================

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Environment variables
API_KEY = os.getenv("NVIDIA_API_KEY")
PORT = int(os.getenv("PORT", 8000))
ENV = os.getenv("ENVIRONMENT", "development")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")

# Model registry
MODEL_REGISTRY = {
    "deepseek": DeepSeekClient,
    "gemma-vision": GemmaVisionClient,
    "llama": LlamaClient,
    "qwen": QwenClient,
    "kimi": KimiClient,
    "shieldgemma": ShieldGemmaClient,
}


# ============================================================================
# Data Models
# ============================================================================

class ModelName(str, Enum):
    """Available AI models."""
    DEEPSEEK = "deepseek"
    GEMMA_VISION = "gemma-vision"
    LLAMA = "llama"
    QWEN = "qwen"
    KIMI = "kimi"
    SHIELDGEMMA = "shieldgemma"


class ChatMessage(BaseModel):
    """Chat message schema."""
    role: str = Field(..., description="Message role: 'user', 'assistant', 'system'")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Chat completion request."""
    model: ModelName = Field(..., description="AI model to use")
    prompt: Optional[str] = Field(None, description="Single prompt input")
    messages: Optional[List[ChatMessage]] = Field(None, description="Message history")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")
    top_p: float = Field(0.9, ge=0.0, le=1.0, description="Top-p sampling")
    max_tokens: int = Field(2048, ge=1, le=8192, description="Max tokens to generate")
    stream: bool = Field(True, description="Stream response")

    class Config:
        json_schema_extra = {
            "example": {
                "model": "deepseek",
                "prompt": "What is machine learning?",
                "temperature": 0.7,
                "top_p": 0.9,
                "max_tokens": 2048,
                "stream": True
            }
        }


class ChatResponse(BaseModel):
    """Chat completion response."""
    model: str
    message: str
    tokens: int = 0
    status: str = "success"


class ModelInfo(BaseModel):
    """Model information schema."""
    name: str
    display_name: str
    description: str
    type: str
    capabilities: List[str]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    environment: str
    available_models: List[str]
    api_key_configured: bool


# ============================================================================
# Application Initialization
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    # Startup
    logger.info(f"Starting StudyX API Server in {ENV} mode")
    logger.info(f"Available models: {list(MODEL_REGISTRY.keys())}")
    if not API_KEY:
        logger.warning("⚠️  NVIDIA_API_KEY not configured - models may not work")
    yield
    # Shutdown
    logger.info("Shutting down StudyX API Server")


app = FastAPI(
    title="StudyX AI Backend",
    description="Multi-model AI inference server with streaming support",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Helper Functions
# ============================================================================

def get_model_client(model_name: ModelName) -> object:
    """Instantiate and return a model client."""
    if model_name not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_name}' not found. Available: {list(MODEL_REGISTRY.keys())}"
        )

    model_class = MODEL_REGISTRY[model_name]
    return model_class(api_key_val=API_KEY)


def stream_generator(model_client, request: ChatRequest) -> Generator:
    """Generate streaming responses from model."""
    try:
        messages = None
        if request.messages:
            messages = [msg.model_dump() for msg in request.messages]

        for chunk in model_client.chat_stream(
            prompt=request.prompt,
            messages=messages,
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
        ):
            if chunk:
                yield f"data: {chunk}\n\n"

    except Exception as e:
        logger.error(f"Streaming error: {str(e)}")
        yield f"data: {{'error': '{str(e)}'}}\n\n"


# ============================================================================
# Routes - Health & Info
# ============================================================================

@app.get("/", tags=["Health"])
async def root():
    """Root endpoint with basic info."""
    return {
        "name": "StudyX AI Backend",
        "status": "online",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "chat": "/chat",
            "models": "/models",
            "health": "/health"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        environment=ENV,
        available_models=list(MODEL_REGISTRY.keys()),
        api_key_configured=bool(API_KEY),
    )


@app.get("/models", tags=["Models"])
async def list_models():
    """List all available models."""
    models_info = {
        "deepseek": ModelInfo(
            name="deepseek",
            display_name="DeepSeek v3.1 Terminus",
            description="Advanced reasoning model with extended thinking capability",
            type="text-generation",
            capabilities=["streaming", "extended-thinking", "reasoning"]
        ),
        "gemma-vision": ModelInfo(
            name="gemma-vision",
            display_name="Gemma Vision 27B",
            description="Multimodal vision-language model",
            type="vision-language",
            capabilities=["streaming", "vision", "image-understanding"]
        ),
        "llama": ModelInfo(
            name="llama",
            display_name="Llama 4 Maverick 17B",
            description="High-performance instruction-tuned language model",
            type="text-generation",
            capabilities=["streaming", "instruction-following"]
        ),
        "qwen": ModelInfo(
            name="qwen",
            display_name="Qwen 3 Coder 480B",
            description="Specialized model for code generation and analysis",
            type="code-generation",
            capabilities=["streaming", "code-generation", "code-analysis"]
        ),
        "kimi": ModelInfo(
            name="kimi",
            display_name="Kimi K2 Instruct",
            description="Efficient instruction-following model",
            type="text-generation",
            capabilities=["streaming", "instruction-following"]
        ),
        "shieldgemma": ModelInfo(
            name="shieldgemma",
            display_name="ShieldGemma 9B",
            description="Safety-focused model for content moderation and detection",
            type="safety-moderation",
            capabilities=["streaming", "content-moderation", "safety-detection"]
        ),
    }
    return {"models": models_info}


# ============================================================================
# Routes - Chat Completion
# ============================================================================

@app.post("/chat", tags=["Chat"])
async def chat_completion(
    request: ChatRequest,
    background_tasks: BackgroundTasks,
    x_api_key: Optional[str] = Header(None),
):
    """
    Chat completion endpoint with optional streaming.

    Supports both single prompt and multi-turn conversations.
    Streaming is recommended for better responsiveness.
    """
    try:
        # Override with header API key if provided
        api_key = x_api_key or API_KEY

        if not api_key:
            raise HTTPException(
                status_code=401,
                detail="API key not configured. Set NVIDIA_API_KEY environment variable or pass X-API-Key header."
            )

        # Get model client
        model_client = get_model_client(request.model)

        # Log request
        logger.info(f"Chat request - Model: {request.model}, Streaming: {request.stream}")

        # Handle streaming response
        if request.stream:
            return StreamingResponse(
                stream_generator(model_client, request),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"}
            )

        # Handle non-streaming response
        messages = None
        if request.messages:
            messages = [msg.model_dump() for msg in request.messages]

        response_text = ""
        for chunk in model_client.chat_stream(
            prompt=request.prompt,
            messages=messages,
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
        ):
            response_text += chunk

        return ChatResponse(
            model=request.model,
            message=response_text,
            status="success"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/chat/stream", tags=["Chat"])
async def chat_stream(request: ChatRequest):
    """
    Streaming chat endpoint (SSE format).

    Returns Server-Sent Events stream for real-time responses.
    """
    try:
        if not API_KEY:
            raise HTTPException(
                status_code=401,
                detail="API key not configured"
            )

        model_client = get_model_client(request.model)

        logger.info(f"Stream request - Model: {request.model}")

        return StreamingResponse(
            stream_generator(model_client, request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Stream error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Routes - Model-Specific Endpoints
# ============================================================================

@app.post("/deepseek", tags=["DeepSeek"])
async def deepseek_chat(request: ChatRequest):
    """DeepSeek chat endpoint with extended thinking."""
    request.model = ModelName.DEEPSEEK
    return await chat_completion(request, BackgroundTasks())


@app.post("/gemma-vision", tags=["Gemma Vision"])
async def gemma_vision_chat(request: ChatRequest):
    """Gemma Vision chat endpoint for multimodal tasks."""
    request.model = ModelName.GEMMA_VISION
    return await chat_completion(request, BackgroundTasks())


@app.post("/llama", tags=["Llama"])
async def llama_chat(request: ChatRequest):
    """Llama chat endpoint."""
    request.model = ModelName.LLAMA
    return await chat_completion(request, BackgroundTasks())


@app.post("/qwen", tags=["Qwen"])
async def qwen_chat(request: ChatRequest):
    """Qwen chat endpoint for coding tasks."""
    request.model = ModelName.QWEN
    return await chat_completion(request, BackgroundTasks())


@app.post("/kimi", tags=["Kimi"])
async def kimi_chat(request: ChatRequest):
    """Kimi chat endpoint."""
    request.model = ModelName.KIMI
    return await chat_completion(request, BackgroundTasks())


@app.post("/shieldgemma", tags=["ShieldGemma"])
async def shieldgemma_chat(request: ChatRequest):
    """ShieldGemma endpoint for safety and moderation."""
    request.model = ModelName.SHIELDGEMMA
    return await chat_completion(request, BackgroundTasks())


# ============================================================================
# Error Handlers
# ============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler."""
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "status_code": 500,
        }
    )


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    logger.info(f"Starting server on 0.0.0.0:{PORT} in {ENV} mode")

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=PORT,
        reload=(ENV == "development"),
        log_level="info",
    )
