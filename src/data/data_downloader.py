import os
import requests
import zipfile
import logging
from pathlib import Path
from io import BytesIO

# 1. Configuration
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger("MovieLensIngestor")

ML_25M_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
OUTPUT_DIR = Path("data/raw")

def download_and_extract(url: str, dest_dir: Path) -> None:
    """Downloads a ZIP file into memory and extracts it directly."""
    logger.info(f"Starting download from: {url}")
    
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if data already exists to avoid re-downloading
    if (dest_dir / "ml-25m" / "ratings.csv").exists():
        logger.info("MovieLens data already exists. Skipping download.")
        return

    try:
        with requests.get(url, stream=True) as response:
            response.raise_for_status()
            total_size = int(response.headers.get('content-length', 0))
            
            # Download to memory (RAM) to avoid writing a temp zip file
            # Note: The zip is ~250MB, which fits easily in modern RAM
            logger.info(f"Downloading {total_size / (1024*1024):.2f} MB...")
            with zipfile.ZipFile(BytesIO(response.content)) as z:
                logger.info("Extracting files...")
                z.extractall(dest_dir)
                
        logger.info(f"Success! Data located at: {dest_dir / 'ml-25m'}")

    except requests.exceptions.RequestException as e:
        logger.error(f"Network error: {e}")
        raise
    except zipfile.BadZipFile:
        logger.error("Downloaded file is not a valid zip archive.")
        raise

if __name__ == "__main__":
    download_and_extract(ML_25M_URL, OUTPUT_DIR)