# PopcornAI Recommender System - Implementation Guide

## Overview

This is a complete dual recommender system combining:
- **Content-Based Filtering**: Movie-to-movie recommendations using genome tags, genres, directors, and runtime
- **Collaborative Filtering**: Personalized user recommendations using SVD matrix factorization

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Data Processing Pipeline

Process raw MovieLens 25M and IMDb datasets:

```bash
python main_data_pipeline.py
```

**Expected runtime**: 1-2 hours
**Memory usage**: 16-20 GB RAM
**Output**: `data/processed/` directory with feature matrices and train/test splits

### 3. Train Models

Train both recommender systems:

```bash
python main_training.py
```

**Expected runtime**:
- Content-based: 30-60 min
- Collaborative (SVD): 20-30 min

**Output**: `models/` directory with trained models

## Project Structure

```
PopcornAI-Movies-Recommender-System/
├── data/
│   ├── raw/                          # Raw datasets (already present)
│   │   ├── ml-25m/
│   │   └── imdb/
│   └── processed/                    # Processed datasets (generated)
│       ├── content_features.npz
│       ├── user_item_matrix.npz
│       ├── train_ratings.parquet
│       ├── test_ratings.parquet
│       └── metadata.json
├── models/                           # Trained models (generated)
│   ├── content_based/
│   │   ├── similarity_matrix.npz
│   │   ├── feature_matrix.npz
│   │   └── metadata.pkl
│   └── collaborative/
│       ├── svd_model.pkl
│       ├── user_factors.npy
│       ├── item_factors.npy
│       └── metadata.pkl
├── src/
│   ├── data/
│   │   ├── data_loader.py           # Load raw CSV/TSV files
│   │   ├── data_merger.py           # Merge MovieLens + IMDb
│   │   ├── feature_engineer.py      # Feature extraction
│   │   └── data_splitter.py         # Train/test splitting
│   ├── models/
│   │   ├── base_recommender.py      # Abstract base class
│   │   ├── content_based.py         # Content-based recommender
│   │   └── collaborative.py         # Collaborative filtering
│   ├── evaluation/
│   │   └── metrics.py               # Evaluation metrics
│   ├── pipelines/
│   │   ├── data_pipeline.py         # Data processing orchestration
│   │   └── training_pipeline.py     # Model training orchestration
│   └── utils/
│       ├── logger.py                # Logging configuration
│       ├── config.py                # Configuration management
│       └── memory_utils.py          # Memory monitoring
├── configs/
│   ├── data_config.yaml             # Data processing configuration
│   └── model_config.yaml            # Model training configuration
├── logs/                            # Log files (generated)
├── main_data_pipeline.py            # Data processing entry point
├── main_training.py                 # Training entry point
└── requirements.txt                 # Python dependencies
```

## Configuration

### Data Processing (`configs/data_config.yaml`)

```yaml
data_processing:
  chunk_size: 500000               # Rows per chunk for large files
  min_user_ratings: 20             # Filter users with fewer ratings
  min_movie_ratings: 50            # Filter movies with fewer ratings
  test_ratio: 0.2                  # Test set ratio
  split_strategy: "user_stratified" # Split strategy

features:
  content:
    use_genome: true               # Use 1,128 genome tag features
    use_genres: true               # Use genre features
    use_directors: true            # Use director features
    use_runtime: true              # Use runtime features
    genome_weight: 1.0             # Feature weights
    genre_weight: 0.5
    director_weight: 0.3
    runtime_weight: 0.1
    top_n_directors: 500           # Number of top directors to encode
```

### Model Training (`configs/model_config.yaml`)

```yaml
content_based:
  similarity_metric: "cosine"
  precompute_all: true             # Precompute similarity matrix (16GB+ RAM)

collaborative:
  algorithm: "svd"                 # Options: "svd", "svdpp", "nmf"
  n_factors: 100                   # Number of latent factors
  n_epochs: 20                     # Training epochs
  lr_all: 0.005                    # Learning rate
  reg_all: 0.02                    # Regularization
  verbose: true                    # Print training progress
```

## Using the Trained Models

### Content-Based Recommender

```python
from pathlib import Path
from src.models.content_based import ContentBasedRecommender

# Load model
model = ContentBasedRecommender(None, None)
model.load(Path("models/content_based"))

# Get similar movies to "Toy Story" (movieId=1)
recommendations = model.recommend(movie_id=1, n=10)

for movie_id, similarity_score in recommendations:
    print(f"Movie {movie_id}: {similarity_score:.4f}")
```

### Collaborative Filtering Recommender

```python
from pathlib import Path
from src.models.collaborative import CollaborativeFilteringRecommender

# Load model
model = CollaborativeFilteringRecommender()
model.load(Path("models/collaborative"))

# Get personalized recommendations for user 1
recommendations = model.recommend(user_id=1, n=10, filter_seen=True)

for movie_id, predicted_rating in recommendations:
    print(f"Movie {movie_id}: {predicted_rating:.2f}")
```

## Expected Performance

### Data Processing
- **Runtime**: 1-2 hours
- **Memory Peak**: 16-20 GB RAM
- **Output Size**: 2-3 GB

### Model Training
- **Content-Based** (precomputed): 30-60 min, ~16 GB RAM, ~15 GB model
- **Collaborative (SVD)**: 20-30 min, ~8 GB RAM, ~200 MB model

### Inference
- **Content-Based** (precomputed): 1-5 ms per query
- **Collaborative (SVD)**: 10-20 ms per query

### Expected Evaluation Metrics

**Collaborative Filtering:**
- RMSE: 0.78-0.82
- Precision@10: 0.15-0.20
- Recall@10: 0.10-0.15
- NDCG@10: 0.30-0.35

**Content-Based:**
- Coverage: 0.60-0.80
- Diversity: 0.40-0.60

## Dataset Information

### MovieLens 25M
- **Movies**: 62,423
- **Users**: ~162,000
- **Ratings**: 25,000,095
- **Genome Tags**: 1,128 curated tags with relevance scores
- **Rating Scale**: 0.5 to 5.0 (half-star increments)

### IMDb
- **Movies**: Filtered to ~62K (matching MovieLens)
- **Features**: Runtime, genres, directors, writers
- **Linking**: via IMDb IDs (tconst)

## Key Features

### Content-Based Filtering
- **Genome Tag Features**: 1,128 ML-derived tag relevance scores per movie
- **Genres**: Multi-label one-hot encoding (MovieLens + IMDb)
- **Directors**: Top-500 directors encoded
- **Runtime**: Normalized runtime minutes
- **Similarity**: Cosine similarity on weighted feature matrix

### Collaborative Filtering
- **Algorithm**: SVD (Singular Value Decomposition)
- **Matrix Factorization**: 100 latent factors
- **Cold-Start Handling**: Filters users/movies with insufficient ratings
- **Sparsity**: ~99.9% (25M ratings / 162K users / 62K movies)

## Troubleshooting

### Memory Issues
If you encounter memory errors:
1. Reduce `chunk_size` in `configs/data_config.yaml`
2. Set `precompute_all: false` in `configs/model_config.yaml` (slower inference)
3. Increase `min_user_ratings` and `min_movie_ratings` to reduce data size

### Missing Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Import Errors
Make sure you're running from the project root directory:
```bash
cd PopcornAI-Movies-Recommender-System
python main_data_pipeline.py
```

## Next Steps

1. **Hyperparameter Tuning**: Experiment with different n_factors, learning rates
2. **Hybrid Recommender**: Combine content-based + collaborative predictions
3. **Evaluation**: Implement evaluation pipeline to measure metrics
4. **API Development**: Create Flask/FastAPI REST endpoints
5. **Deployment**: Docker containerization for production

## Architecture Highlights

- **Modular Design**: Separate modules for data, models, evaluation, pipelines
- **Memory Optimization**: Sparse matrices, chunked processing, efficient dtypes
- **Scalability**: Handles 25M ratings with 16GB RAM
- **Reproducibility**: Configuration files, random seeds, logging
- **Extensibility**: Abstract base classes, plugin architecture

## License

[Your License Here]

## Contributors

[Your Name]
