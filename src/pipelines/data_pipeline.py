"""
Data processing pipeline for PopcornAI recommender system.
Orchestrates the full data transformation workflow.
"""

import pandas as pd
import numpy as np
import scipy.sparse as sp
import json
import logging
from pathlib import Path
from src.data.data_loader import DataLoader
from src.data.data_merger import DataMerger
from src.data.feature_engineer import FeatureEngineer
from src.data.data_splitter import DataSplitter
from src.utils.memory_utils import log_memory_usage


def run_data_pipeline(
    base_path: Path,
    output_path: Path,
    config: dict
) -> None:
    """
    Execute full data processing pipeline.

    Args:
        base_path: Path to raw data directory
        output_path: Path to save processed data
        config: Configuration dictionary

    Steps:
    1. Load raw data
    2. Merge MovieLens + IMDb
    3. Engineer features
    4. Split train/test
    5. Save processed datasets
    """
    logger = logging.getLogger("DataPipeline")
    logger.info("=" * 80)
    logger.info("=== Starting Data Processing Pipeline ===")
    logger.info("=" * 80)

    # Extract configuration
    chunk_size = config.get('data_processing', {}).get('chunk_size', 500_000)
    min_user_ratings = config.get('data_processing', {}).get('min_user_ratings', 20)
    min_movie_ratings = config.get('data_processing', {}).get('min_movie_ratings', 50)
    test_ratio = config.get('data_processing', {}).get('test_ratio', 0.2)
    split_strategy = config.get('data_processing', {}).get('split_strategy', 'user_stratified')

    feature_config = config.get('features', {}).get('content', {})

    # Step 1: Load data
    logger.info("-" * 80)
    logger.info("STEP 1: Loading raw data")
    logger.info("-" * 80)

    loader = DataLoader(base_path, chunk_size)
    movies = loader.load_movies()
    links = loader.load_links()
    genome_tags = loader.load_genome_tags()

    # Load ratings
    logger.info("Loading ratings...")
    ratings_chunks = []
    for chunk in loader.load_ratings_chunked():
        ratings_chunks.append(chunk)
    ratings = pd.concat(ratings_chunks, ignore_index=True)
    logger.info(f"Loaded {len(ratings):,} ratings")
    log_memory_usage("After loading ratings", logger)

    # Step 2: Merge datasets
    logger.info("-" * 80)
    logger.info("STEP 2: Merging MovieLens + IMDb data")
    logger.info("-" * 80)

    merger = DataMerger(loader)
    merged_movies = merger.merge_movie_metadata()
    logger.info(f"Merged metadata for {len(merged_movies):,} movies")

    genome_scores = merger.aggregate_genome_scores()
    logger.info(f"Aggregated genome scores: {genome_scores.shape}")
    log_memory_usage("After merging datasets", logger)

    # Step 3: Feature engineering
    logger.info("-" * 80)
    logger.info("STEP 3: Engineering features")
    logger.info("-" * 80)

    engineer = FeatureEngineer(merged_movies, genome_scores)

    # Content-based features
    content_features = engineer.create_combined_content_features(
        use_genome=feature_config.get('use_genome', True),
        use_genres=feature_config.get('use_genres', True),
        use_directors=feature_config.get('use_directors', True),
        use_runtime=feature_config.get('use_runtime', True),
        genome_weight=feature_config.get('genome_weight', 1.0),
        genre_weight=feature_config.get('genre_weight', 0.5),
        director_weight=feature_config.get('director_weight', 0.3),
        runtime_weight=feature_config.get('runtime_weight', 0.1),
        top_n_directors=feature_config.get('top_n_directors', 500)
    )
    logger.info(f"Content feature matrix shape: {content_features.shape}")

    # Collaborative features
    user_item_matrix, user_ids, movie_ids_cf = engineer.create_user_item_matrix(
        ratings,
        min_user_ratings=min_user_ratings,
        min_movie_ratings=min_movie_ratings
    )
    logger.info(f"User-item matrix shape: {user_item_matrix.shape}")
    log_memory_usage("After feature engineering", logger)

    # Step 4: Train/test split
    logger.info("-" * 80)
    logger.info("STEP 4: Creating train/test split")
    logger.info("-" * 80)

    splitter = DataSplitter(ratings)

    if split_strategy == 'temporal':
        train_ratings, test_ratings = splitter.temporal_split(test_ratio=test_ratio)
    elif split_strategy == 'random':
        train_ratings, test_ratings = splitter.random_split(test_ratio=test_ratio)
    else:  # user_stratified
        train_ratings, test_ratings = splitter.user_stratified_split(test_ratio=test_ratio)

    logger.info(f"Train: {len(train_ratings):,} ratings, Test: {len(test_ratings):,} ratings")

    # Step 5: Save processed data
    logger.info("-" * 80)
    logger.info("STEP 5: Saving processed datasets")
    logger.info("-" * 80)

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save feature matrices
    sp.save_npz(output_path / 'content_features.npz', content_features)
    logger.info(f"Saved content features: {output_path / 'content_features.npz'}")

    sp.save_npz(output_path / 'user_item_matrix.npz', user_item_matrix)
    logger.info(f"Saved user-item matrix: {output_path / 'user_item_matrix.npz'}")

    # Save merged movie metadata
    merged_movies.to_parquet(output_path / 'merged_movies.parquet', index=False)
    logger.info(f"Saved movie metadata: {output_path / 'merged_movies.parquet'}")

    # Save train/test splits
    train_ratings.to_parquet(output_path / 'train_ratings.parquet', index=False)
    test_ratings.to_parquet(output_path / 'test_ratings.parquet', index=False)
    logger.info(f"Saved train/test splits")

    # Save ID mappings
    np.save(output_path / 'user_ids.npy', user_ids)
    np.save(output_path / 'movie_ids.npy', movie_ids_cf)
    np.save(output_path / 'content_movie_ids.npy', merged_movies['movieId'].values)
    logger.info(f"Saved ID mappings")

    # Save metadata
    metadata = {
        'n_users': int(len(user_ids)),
        'n_movies': int(len(movie_ids_cf)),
        'n_ratings_train': int(len(train_ratings)),
        'n_ratings_test': int(len(test_ratings)),
        'content_feature_dim': int(content_features.shape[1]),
        'sparsity': float(1 - user_item_matrix.nnz / (user_item_matrix.shape[0] * user_item_matrix.shape[1])),
        'min_user_ratings': min_user_ratings,
        'min_movie_ratings': min_movie_ratings,
        'test_ratio': test_ratio,
        'split_strategy': split_strategy
    }

    with open(output_path / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved metadata: {output_path / 'metadata.json'}")

    logger.info("=" * 80)
    logger.info(f"=== Data Pipeline Completed Successfully ===")
    logger.info(f"=== Output directory: {output_path} ===")
    logger.info("=" * 80)
    log_memory_usage("Pipeline completion", logger)
