"""
FastAPI application for PopcornAI recommender system.
Provides REST API endpoints for movie recommendations.
"""

import logging
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import (
    CollaborativeRecommendationRequest,
    CollaborativeRecommendationResponse,
    ContentBasedRecommendationRequest,
    ContentBasedRecommendationResponse,
    NewUserRecommendationRequest,
    NewUserRecommendationResponse,
    BatchRecommendationRequest,
    BatchRecommendationResponse,
    HealthResponse,
    ErrorResponse
)
from api.utils import (
    initialize_models,
    get_model_manager,
    RecommendationEngine
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="PopcornAI Recommender API",
    description="REST API for movie recommendations using content-based and collaborative filtering",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global recommendation engine
recommendation_engine: Optional[RecommendationEngine] = None


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    global recommendation_engine

    try:
        logger.info("Starting PopcornAI API...")

        # Initialize models
        models_path = Path("models")
        if not models_path.exists():
            logger.warning(f"Models path not found: {models_path}")
            logger.warning("API will start but endpoints will fail until models are loaded")
        else:
            initialize_models(models_path)
            model_manager = get_model_manager()
            recommendation_engine = RecommendationEngine(model_manager)
            logger.info("Recommendation engine initialized successfully")

    except Exception as e:
        logger.error(f"Error during startup: {e}")
        logger.warning("API started but models not loaded. Some endpoints may not work.")


@app.get("/", tags=["General"])
async def root():
    """Root endpoint."""
    return {
        "message": "Welcome to PopcornAI Recommender API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["General"],
    summary="Health check",
    description="Check API health and model loading status"
)
async def health_check():
    """Health check endpoint."""
    try:
        model_manager = get_model_manager()
        models_loaded = {
            "content_based": model_manager.content_model is not None,
            "collaborative": model_manager.collab_model is not None
        }
        status_msg = "healthy" if all(models_loaded.values()) else "degraded"
    except RuntimeError:
        models_loaded = {
            "content_based": False,
            "collaborative": False
        }
        status_msg = "unhealthy"

    return HealthResponse(
        status=status_msg,
        models_loaded=models_loaded,
        version="1.0.0"
    )


@app.post(
    "/recommendations/collaborative",
    response_model=CollaborativeRecommendationResponse,
    tags=["Recommendations"],
    summary="Get personalized recommendations for existing user",
    description="Get personalized movie recommendations using collaborative filtering for an existing user",
    responses={
        404: {"model": ErrorResponse, "description": "User not found"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    }
)
async def get_collaborative_recommendations(
    request: CollaborativeRecommendationRequest
):
    """Get collaborative filtering recommendations for a user."""
    if recommendation_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommendation engine not initialized"
        )

    try:
        recommendations = recommendation_engine.get_collaborative_recommendations(
            user_id=request.user_id,
            n=request.n,
            filter_seen=request.filter_seen,
            min_rating=request.min_rating
        )

        return CollaborativeRecommendationResponse(
            user_id=request.user_id,
            recommendations=recommendations,
            total_recommendations=len(recommendations)
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error in collaborative recommendations: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.post(
    "/recommendations/content-based",
    response_model=ContentBasedRecommendationResponse,
    tags=["Recommendations"],
    summary="Get similar movies",
    description="Get similar movies to a given movie using content-based filtering",
    responses={
        404: {"model": ErrorResponse, "description": "Movie not found"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    }
)
async def get_content_based_recommendations(
    request: ContentBasedRecommendationRequest
):
    """Get content-based recommendations (similar movies)."""
    if recommendation_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommendation engine not initialized"
        )

    try:
        # Get movie title for query movie
        model_manager = get_model_manager()
        query_title = model_manager.get_movie_title(request.movie_id)

        recommendations = recommendation_engine.get_content_based_recommendations(
            movie_id=request.movie_id,
            n=request.n,
            min_similarity=request.min_similarity
        )

        return ContentBasedRecommendationResponse(
            query_movie_id=request.movie_id,
            query_movie_title=query_title,
            recommendations=recommendations,
            total_recommendations=len(recommendations)
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error in content-based recommendations: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.post(
    "/recommendations/new-user",
    response_model=NewUserRecommendationResponse,
    tags=["Recommendations"],
    summary="Get recommendations for new user (cold-start)",
    description="Get recommendations for a new user based on their initial ratings using various cold-start strategies",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    }
)
async def get_new_user_recommendations(
    request: NewUserRecommendationRequest
):
    """Get recommendations for a new user (cold-start scenario)."""
    if recommendation_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommendation engine not initialized"
        )

    try:
        # Convert string keys to int
        rated_movies = {int(k): v for k, v in request.rated_movies.items()}

        recommendations, strategy_used = recommendation_engine.get_new_user_recommendations(
            rated_movies=rated_movies,
            n=request.n,
            strategy=request.strategy
        )

        return NewUserRecommendationResponse(
            recommendations=recommendations,
            total_recommendations=len(recommendations),
            strategy_used=strategy_used,
            input_movies_count=len(rated_movies)
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error in new user recommendations: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.post(
    "/recommendations/batch",
    response_model=BatchRecommendationResponse,
    tags=["Recommendations"],
    summary="Get recommendations for multiple users",
    description="Get personalized recommendations for multiple users in a single request (batch processing)",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    }
)
async def get_batch_recommendations(
    request: BatchRecommendationRequest
):
    """Get recommendations for multiple users (batch processing)."""
    if recommendation_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommendation engine not initialized"
        )

    try:
        recommendations = recommendation_engine.get_batch_recommendations(
            user_ids=request.user_ids,
            n=request.n,
            filter_seen=request.filter_seen
        )

        return BatchRecommendationResponse(
            recommendations=recommendations,
            total_users=len(recommendations),
            recommendations_per_user=request.n
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error in batch recommendations: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error", "error_code": "INTERNAL_ERROR"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
