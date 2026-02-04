"""
Memory monitoring utilities for PopcornAI recommender system.
Tracks memory usage during pipeline execution.
"""

import psutil
import logging
from typing import Optional


def get_memory_usage_gb() -> float:
    """
    Get current process memory usage in GB.

    Returns:
        Memory usage in gigabytes
    """
    process = psutil.Process()
    mem_info = process.memory_info()
    return mem_info.rss / (1024 ** 3)


def log_memory_usage(stage: str, logger: Optional[logging.Logger] = None) -> None:
    """
    Log current memory usage with stage label.

    Args:
        stage: Label for the current processing stage
        logger: Logger instance (uses root logger if None)
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    mem_gb = get_memory_usage_gb()
    logger.info(f"[{stage}] Memory usage: {mem_gb:.2f} GB")


def check_memory_threshold(
    threshold_gb: float = 20.0,
    logger: Optional[logging.Logger] = None
) -> bool:
    """
    Check if memory usage exceeds threshold and log warning.

    Args:
        threshold_gb: Memory threshold in GB
        logger: Logger instance (uses root logger if None)

    Returns:
        True if memory exceeds threshold, False otherwise
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    mem_gb = get_memory_usage_gb()

    if mem_gb > threshold_gb:
        logger.warning(f"Memory usage ({mem_gb:.2f} GB) exceeds threshold ({threshold_gb} GB)")
        return True

    return False


def get_available_memory_gb() -> float:
    """
    Get available system memory in GB.

    Returns:
        Available memory in gigabytes
    """
    mem = psutil.virtual_memory()
    return mem.available / (1024 ** 3)


def estimate_memory_for_matrix(rows: int, cols: int, dtype_size: int = 4) -> float:
    """
    Estimate memory required for a dense matrix in GB.

    Args:
        rows: Number of rows
        cols: Number of columns
        dtype_size: Size of data type in bytes (4 for float32, 8 for float64)

    Returns:
        Estimated memory in gigabytes
    """
    total_bytes = rows * cols * dtype_size
    return total_bytes / (1024 ** 3)
