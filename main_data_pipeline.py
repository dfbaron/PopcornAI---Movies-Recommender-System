"""
Main entry point for data processing pipeline.
Run this script to process raw MovieLens and IMDb data.

Usage:
    python main_data_pipeline.py
"""

from pathlib import Path
from src.utils.logger import setup_logging
from src.utils.config import load_config
from src.pipelines.data_pipeline import run_data_pipeline


def main():
    """Main function to run data processing pipeline."""
    # Setup logging
    setup_logging(log_dir=Path("logs"), log_level="INFO")

    # Load configuration
    config = load_config(Path("configs/data_config.yaml"))

    # Define paths
    base_path = Path("data/raw")
    output_path = Path("data/processed")

    # Run pipeline
    run_data_pipeline(base_path, output_path, config)


if __name__ == "__main__":
    main()
