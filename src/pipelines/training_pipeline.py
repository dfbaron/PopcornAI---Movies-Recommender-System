"""
Model training pipeline for PopcornAI recommender system.
Orchestrates training of both content-based and collaborative filtering models.
"""

import pandas as pd
import numpy as np
import scipy.sparse as sp
import logging
from pathlib import Path
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative import CollaborativeFilteringRecommender
from src.utils.memory_utils import log_memory_usage


def run_training_pipeline(
    processed_data_path: Path,
    models_output_path: Path,
    config: dict
) -> tuple:
    """
    Execute full model training pipeline.

    Args:
        processed_data_path: Path to processed data directory
        models_output_path: Path to save trained models
        config: Configuration dictionary

    Returns:
        (content_model, collab_model) tuple
    """
    logger = logging.getLogger("TrainingPipeline")
    logger.info("=" * 80)
    logger.info("=== Starting Model Training Pipeline ===")
    logger.info("=" * 80)

    processed_data_path = Path(processed_data_path)
    models_output_path = Path(models_output_path)

    # Extract configuration
    content_config = config.get('content_based', {})
    collab_config = config.get('collaborative', {})

    # Train content-based model
    logger.info("-" * 80)
    logger.info("STEP 1: Training Content-Based Model")
    logger.info("-" * 80)

    # Load content features
    content_features = sp.load_npz(processed_data_path / 'content_features.npz')
    content_movie_ids = np.load(processed_data_path / 'content_movie_ids.npy')

    content_model = ContentBasedRecommender(
        feature_matrix=content_features,
        movie_ids=content_movie_ids,
        similarity_metric=content_config.get('similarity_metric', 'cosine')
    )

    content_model.fit(precompute_all=content_config.get('precompute_all', True))

    # Save content-based model
    content_output_path = models_output_path / 'content_based'
    content_model.save(content_output_path)
    logger.info(f"Content-based model saved to: {content_output_path}")
    log_memory_usage("After content-based training", logger)

    # Train collaborative filtering model
    logger.info("-" * 80)
    logger.info("STEP 2: Training Collaborative Filtering Model")
    logger.info("-" * 80)

    # Load training ratings
    train_ratings = pd.read_parquet(processed_data_path / 'train_ratings.parquet')

    collab_model = CollaborativeFilteringRecommender(
        n_factors=collab_config.get('n_factors', 100),
        n_epochs=collab_config.get('n_epochs', 20),
        lr_all=collab_config.get('lr_all', 0.005),
        reg_all=collab_config.get('reg_all', 0.02),
        algorithm=collab_config.get('algorithm', 'svd'),
        verbose=collab_config.get('verbose', True)
    )

    collab_model.fit(train_ratings)

    # Save collaborative model
    collab_output_path = models_output_path / 'collaborative'
    collab_model.save(collab_output_path)
    logger.info(f"Collaborative filtering model saved to: {collab_output_path}")
    log_memory_usage("After collaborative training", logger)

    logger.info("=" * 80)
    logger.info("=== Model Training Pipeline Completed Successfully ===")
    logger.info("=" * 80)

    return content_model, collab_model
