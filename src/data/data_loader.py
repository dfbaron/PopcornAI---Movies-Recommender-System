"""
Data loader module for PopcornAI recommender system.
Efficiently loads MovieLens 25M and IMDb datasets with chunking support for large files.
"""

import pandas as pd
import logging
from pathlib import Path
from typing import Iterator, Optional, Set
from src.utils.memory_utils import log_memory_usage


class DataLoader:
    """Efficient data loader with chunking support for large datasets."""

    def __init__(self, base_path: Path, chunk_size: int = 500_000):
        """
        Initialize data loader.

        Args:
            base_path: Base directory containing raw data
            chunk_size: Number of rows per chunk for large files
        """
        self.base_path = Path(base_path)
        self.chunk_size = chunk_size
        self.logger = logging.getLogger(self.__class__.__name__)

        # Define paths
        self.ml_path = self.base_path / "ml-25m"
        self.imdb_path = self.base_path / "imdb"

    def load_movies(self) -> pd.DataFrame:
        """
        Load MovieLens movies.csv (~62K rows).

        Returns:
            DataFrame with columns: movieId, title, genres
        """
        self.logger.info("Loading movies.csv...")
        movies_path = self.ml_path / "movies.csv"

        movies = pd.read_csv(
            movies_path,
            dtype={'movieId': 'int32', 'title': 'str', 'genres': 'str'}
        )

        self.logger.info(f"Loaded {len(movies):,} movies")
        log_memory_usage("After loading movies", self.logger)

        return movies

    def load_ratings_chunked(self) -> Iterator[pd.DataFrame]:
        """
        Load ratings.csv in chunks (25M rows).

        Yields:
            DataFrame chunks with columns: userId, movieId, rating, timestamp
        """
        self.logger.info(f"Loading ratings.csv in chunks of {self.chunk_size:,}...")
        ratings_path = self.ml_path / "ratings.csv"

        dtype_ratings = {
            'userId': 'int32',
            'movieId': 'int32',
            'rating': 'float32',
            'timestamp': 'int64'
        }

        chunk_num = 0
        for chunk in pd.read_csv(ratings_path, chunksize=self.chunk_size, dtype=dtype_ratings):
            chunk_num += 1
            if chunk_num % 10 == 0:
                self.logger.info(f"Loaded chunk {chunk_num} ({chunk_num * self.chunk_size:,} rows processed)")
                log_memory_usage(f"Ratings chunk {chunk_num}", self.logger)
            yield chunk

    def load_ratings(self) -> pd.DataFrame:
        """
        Load full ratings.csv (25M rows) - use with caution for memory.

        Returns:
            DataFrame with columns: userId, movieId, rating, timestamp
        """
        self.logger.info("Loading full ratings.csv...")
        ratings_path = self.ml_path / "ratings.csv"

        dtype_ratings = {
            'userId': 'int32',
            'movieId': 'int32',
            'rating': 'float32',
            'timestamp': 'int64'
        }

        ratings = pd.read_csv(ratings_path, dtype=dtype_ratings)

        self.logger.info(f"Loaded {len(ratings):,} ratings")
        log_memory_usage("After loading ratings", self.logger)

        return ratings

    def load_genome_scores_chunked(self) -> Iterator[pd.DataFrame]:
        """
        Load genome-scores.csv in chunks (15.5M rows).

        Yields:
            DataFrame chunks with columns: movieId, tagId, relevance
        """
        self.logger.info(f"Loading genome-scores.csv in chunks of {self.chunk_size:,}...")
        genome_scores_path = self.ml_path / "genome-scores.csv"

        dtype_genome = {
            'movieId': 'int32',
            'tagId': 'int16',
            'relevance': 'float32'
        }

        chunk_num = 0
        for chunk in pd.read_csv(genome_scores_path, chunksize=self.chunk_size, dtype=dtype_genome):
            chunk_num += 1
            if chunk_num % 10 == 0:
                self.logger.info(f"Loaded chunk {chunk_num} ({chunk_num * self.chunk_size:,} rows processed)")
            yield chunk

    def load_genome_tags(self) -> pd.DataFrame:
        """
        Load genome-tags.csv (1,128 rows).

        Returns:
            DataFrame with columns: tagId, tag
        """
        self.logger.info("Loading genome-tags.csv...")
        genome_tags_path = self.ml_path / "genome-tags.csv"

        genome_tags = pd.read_csv(
            genome_tags_path,
            dtype={'tagId': 'int16', 'tag': 'str'}
        )

        self.logger.info(f"Loaded {len(genome_tags):,} genome tags")

        return genome_tags

    def load_links(self) -> pd.DataFrame:
        """
        Load links.csv for MovieLens-IMDb mapping (62K rows).

        Returns:
            DataFrame with columns: movieId, imdbId, tmdbId
        """
        self.logger.info("Loading links.csv...")
        links_path = self.ml_path / "links.csv"

        links = pd.read_csv(
            links_path,
            dtype={'movieId': 'int32', 'imdbId': 'str', 'tmdbId': 'float'}
        )

        self.logger.info(f"Loaded {len(links):,} movie links")

        return links

    def load_tags(self) -> pd.DataFrame:
        """
        Load tags.csv (1.09M rows) - user-generated tags.

        Returns:
            DataFrame with columns: userId, movieId, tag, timestamp
        """
        self.logger.info("Loading tags.csv...")
        tags_path = self.ml_path / "tags.csv"

        dtype_tags = {
            'userId': 'int32',
            'movieId': 'int32',
            'tag': 'str',
            'timestamp': 'int64'
        }

        tags = pd.read_csv(tags_path, dtype=dtype_tags)

        self.logger.info(f"Loaded {len(tags):,} user tags")
        log_memory_usage("After loading tags", self.logger)

        return tags

    def load_imdb_title_basics(
        self,
        filter_movies_only: bool = True,
        relevant_tconsts: Optional[Set[str]] = None
    ) -> pd.DataFrame:
        """
        Load IMDb title.basics.tsv (12.2M rows, filter to relevant movies).

        Args:
            filter_movies_only: If True, filter to titleType='movie'
            relevant_tconsts: If provided, filter to this set of tconst values

        Returns:
            DataFrame with columns: tconst, titleType, primaryTitle, originalTitle,
                                   isAdult, startYear, endYear, runtimeMinutes, genres
        """
        self.logger.info("Loading IMDb title.basics.tsv...")
        title_basics_path = self.imdb_path / "title.basics.tsv"

        # Read with low_memory=False to avoid dtype warnings
        title_basics = pd.read_csv(
            title_basics_path,
            sep='\t',
            na_values='\\N',
            low_memory=False
        )

        initial_count = len(title_basics)

        # Filter to movies only
        if filter_movies_only:
            title_basics = title_basics[title_basics['titleType'] == 'movie'].copy()
            self.logger.info(f"Filtered to {len(title_basics):,} movies (from {initial_count:,} titles)")

        # Filter to relevant tconsts
        if relevant_tconsts is not None:
            title_basics = title_basics[title_basics['tconst'].isin(relevant_tconsts)].copy()
            self.logger.info(f"Filtered to {len(title_basics):,} relevant titles")

        # Convert data types
        if 'startYear' in title_basics.columns:
            title_basics['startYear'] = pd.to_numeric(title_basics['startYear'], errors='coerce').astype('Int16')
        if 'endYear' in title_basics.columns:
            title_basics['endYear'] = pd.to_numeric(title_basics['endYear'], errors='coerce').astype('Int16')
        if 'runtimeMinutes' in title_basics.columns:
            title_basics['runtimeMinutes'] = pd.to_numeric(title_basics['runtimeMinutes'], errors='coerce').astype('Int16')

        log_memory_usage("After loading title.basics", self.logger)

        return title_basics

    def load_imdb_crew(self, relevant_tconsts: Optional[Set[str]] = None) -> pd.DataFrame:
        """
        Load IMDb title.crew.tsv (12.2M rows), optionally filtered.

        Args:
            relevant_tconsts: If provided, filter to this set of tconst values

        Returns:
            DataFrame with columns: tconst, directors, writers
        """
        self.logger.info("Loading IMDb title.crew.tsv...")
        title_crew_path = self.imdb_path / "title.crew.tsv"

        title_crew = pd.read_csv(
            title_crew_path,
            sep='\t',
            na_values='\\N',
            dtype={'tconst': 'str', 'directors': 'str', 'writers': 'str'}
        )

        # Filter to relevant tconsts
        if relevant_tconsts is not None:
            initial_count = len(title_crew)
            title_crew = title_crew[title_crew['tconst'].isin(relevant_tconsts)].copy()
            self.logger.info(f"Filtered to {len(title_crew):,} relevant titles (from {initial_count:,})")

        log_memory_usage("After loading title.crew", self.logger)

        return title_crew

    def load_imdb_names(self, relevant_nconsts: Optional[Set[str]] = None) -> pd.DataFrame:
        """
        Load IMDb name.basics.tsv (15M rows), optionally filtered.

        Args:
            relevant_nconsts: If provided, filter to this set of nconst values

        Returns:
            DataFrame with columns: nconst, primaryName, birthYear, deathYear,
                                   primaryProfession, knownForTitles
        """
        self.logger.info("Loading IMDb name.basics.tsv...")
        name_basics_path = self.imdb_path / "name.basics.tsv"

        name_basics = pd.read_csv(
            name_basics_path,
            sep='\t',
            na_values='\\N',
            dtype={
                'nconst': 'str',
                'primaryName': 'str',
                'birthYear': 'str',
                'deathYear': 'str',
                'primaryProfession': 'str',
                'knownForTitles': 'str'
            }
        )

        # Filter to relevant nconsts
        if relevant_nconsts is not None:
            initial_count = len(name_basics)
            name_basics = name_basics[name_basics['nconst'].isin(relevant_nconsts)].copy()
            self.logger.info(f"Filtered to {len(name_basics):,} relevant names (from {initial_count:,})")

        log_memory_usage("After loading name.basics", self.logger)

        return name_basics

    def load_imdb_ratings(self, relevant_tconsts: Optional[Set[str]] = None) -> pd.DataFrame:
        """
        Load IMDb title.ratings.tsv (1.6M rows), optionally filtered.

        Args:
            relevant_tconsts: If provided, filter to this set of tconst values

        Returns:
            DataFrame with columns: tconst, averageRating, numVotes
        """
        self.logger.info("Loading IMDb title.ratings.tsv...")
        title_ratings_path = self.imdb_path / "title.ratings.tsv"

        title_ratings = pd.read_csv(
            title_ratings_path,
            sep='\t',
            dtype={
                'tconst': 'str',
                'averageRating': 'float32',
                'numVotes': 'int32'
            }
        )

        # Filter to relevant tconsts
        if relevant_tconsts is not None:
            initial_count = len(title_ratings)
            title_ratings = title_ratings[title_ratings['tconst'].isin(relevant_tconsts)].copy()
            self.logger.info(f"Filtered to {len(title_ratings):,} relevant ratings (from {initial_count:,})")

        return title_ratings
