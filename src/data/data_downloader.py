import os
import gzip
import shutil
import zipfile
import logging
import requests
from pathlib import Path
from io import BytesIO
from typing import List

# ==========================================
# 1. Configuration & Constants
# ==========================================
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger("DataIngestionPipeline")

# Paths
BASE_DATA_DIR = Path("data/raw")
IMDB_OUTPUT_DIR = BASE_DATA_DIR / "imdb"
MOVIELENS_OUTPUT_DIR = BASE_DATA_DIR # MovieLens zip already contains a subfolder 'ml-25m'

# External URLs
ML_25M_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
IMDB_BASE_URL = "https://datasets.imdbws.com/"
IMDB_FILES = [
    "title.basics.tsv.gz",
    "title.ratings.tsv.gz",
    "name.basics.tsv.gz",
    "title.crew.tsv.gz",
]

# ==========================================
# 2. Helper Functions
# ==========================================
def setup_directories() -> None:
    """Creates necessary subdirectories if they don't exist."""
    IMDB_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MOVIELENS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def download_stream_to_disk(url: str, dest_path: Path, chunk_size: int = 8192) -> None:
    """Streams a large file from URL to disk to avoid memory overflow."""
    with requests.get(url, stream=True) as response:
        response.raise_for_status()
        with open(dest_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                f.write(chunk)

# ==========================================
# 3. Task: MovieLens Ingestion
# ==========================================
def ingest_movielens() -> None:
    """Downloads and extracts MovieLens-25M dataset in memory."""
    logger.info("--- Starting Task: MovieLens Ingestion ---")
    
    # Idempotency Check
    expected_file = MOVIELENS_OUTPUT_DIR / "ml-25m" / "ratings.csv"
    if expected_file.exists():
        logger.info(f"Skipping MovieLens: Found existing data at {expected_file}")
        return

    try:
        logger.info(f"Downloading ZIP from: {ML_25M_URL}")
        with requests.get(ML_25M_URL, stream=True) as response:
            response.raise_for_status()
            total_size_mb = int(response.headers.get('content-length', 0)) / (1024 * 1024)
            logger.info(f"File size: {total_size_mb:.2f} MB. Extracting in memory...")
            
            with zipfile.ZipFile(BytesIO(response.content)) as z:
                z.extractall(MOVIELENS_OUTPUT_DIR)
                
        logger.info("MovieLens Ingestion: SUCCESS")

    except Exception as e:
        logger.error(f"MovieLens Ingestion FAILED: {e}")
        raise

# ==========================================
# 4. Task: IMDb Ingestion
# ==========================================
def ingest_imdb() -> None:
    """Downloads and extracts separate IMDb GZIP files."""
    logger.info("--- Starting Task: IMDb Ingestion ---")
    
    for filename in IMDB_FILES:
        file_url = IMDB_BASE_URL + filename
        gz_path = IMDB_OUTPUT_DIR / filename
        tsv_path = IMDB_OUTPUT_DIR / filename.replace('.gz', '')

        # Idempotency Check
        if tsv_path.exists():
            logger.info(f"Skipping {filename}: Extracted file already exists.")
            continue

        try:
            # Step A: Download
            logger.info(f"Downloading {filename}...")
            download_stream_to_disk(file_url, gz_path)

            # Step B: Extract
            logger.info(f"Extracting {filename}...")
            with gzip.open(gz_path, 'rb') as f_in:
                with open(tsv_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            
            # Step C: Cleanup
            os.remove(gz_path)
            logger.info(f"Processed: {tsv_path.name}")

        except Exception as e:
            logger.error(f"Failed to process {filename}: {e}")
            # We explicitly do NOT raise here to allow other files to try downloading
            continue

    logger.info("IMDb Ingestion: FINISHED")

# ==========================================
# 5. Main Pipeline Orchestrator
# ==========================================
def run_pipeline():
    setup_directories()
    
    try:
        ingest_movielens()
        ingest_imdb()
        logger.info("=== All Data Ingestion Tasks Completed Successfully ===")
        
    except Exception as e:
        logger.critical(f"Pipeline crashed completely: {e}")
        exit(1)

if __name__ == "__main__":
    run_pipeline()