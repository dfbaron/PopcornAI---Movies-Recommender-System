"""
Main entry point for model training pipeline.
Run this script to train both content-based and collaborative filtering models.

Usage:
    python main_training.py
"""

from pathlib import Path
from src.utils.logger import setup_logging
from src.utils.config import load_config
from src.pipelines.training_pipeline import run_training_pipeline


def main():
    """Main function to run model training pipeline."""
    # Setup logging
    setup_logging(log_dir=Path("logs"), log_level="INFO")

    # Load configuration
    config = load_config(Path("configs/model_config.yaml"))

    # Define paths
    processed_data_path = Path("data/processed")
    models_output_path = Path("models")

    # Run training pipeline
    content_model, collab_model = run_training_pipeline(
        processed_data_path,
        models_output_path,
        config
    )

    print("\n" + "=" * 80)
    print("Training completed successfully!")
    print(f"Content-based model: models/content_based/")
    print(f"Collaborative model: models/collaborative/")
    print("=" * 80)


if __name__ == "__main__":
    main()
