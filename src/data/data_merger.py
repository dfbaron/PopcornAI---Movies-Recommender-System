"""
Data merger module for PopcornAI recommender system.
Merges MovieLens and IMDb datasets via ID mapping.
"""

import pandas as pd
import logging
from pathlib import Path
from typing import Tuple
from src.data.data_loader import DataLoader
from src.utils.memory_utils import log_memory_usage


class DataMerger:
    """Merges MovieLens and IMDb datasets."""

    def __init__(self, data_loader: DataLoader):
        """
        Initialize data merger.

        Args:
            data_loader: DataLoader instance for loading raw data
        """
        self.loader = data_loader
        self.logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def convert_imdbid_to_tconst(imdb_id: str) -> str:
        """
        Convert numeric imdbId to tconst format.

        Args:
            imdb_id: IMDb ID as string (e.g., "114709")

        Returns:
            tconst format (e.g., "tt0114709")
        """
        try:
            # Handle NaN or missing values
            if pd.isna(imdb_id):
                return None
            # Convert to int then format with leading zeros
            return f"tt{int(float(imdb_id)):07d}"
        except (ValueError, TypeError):
            return None

    def create_movie_id_mapping(self) -> pd.DataFrame:
        """
        Create mapping between movieId and tconst.

        Returns:
            DataFrame with columns: movieId, tconst
        """
        self.logger.info("Creating movieId <-> tconst mapping...")

        links = self.loader.load_links()

        # Convert imdbId to tconst
        links['tconst'] = links['imdbId'].apply(self.convert_imdbid_to_tconst)

        # Drop rows where conversion failed
        initial_count = len(links)
        links = links.dropna(subset=['tconst'])
        self.logger.info(f"Mapped {len(links):,} movies (dropped {initial_count - len(links):,} with invalid IMDb IDs)")

        return links[['movieId', 'tconst']]

    def merge_movie_metadata(self) -> pd.DataFrame:
        """
        Merge movies.csv + links.csv + IMDb data.

        Returns:
            DataFrame with comprehensive movie metadata including:
            - movieId, title, year, genres_ml, genres_imdb
            - runtime_minutes, director_ids, director_names
            - writer_ids, writer_names, tconst
        """
        self.logger.info("=== Starting Movie Metadata Merge ===")

        # Load MovieLens data
        movies = self.loader.load_movies()
        id_mapping = self.create_movie_id_mapping()

        # Merge MovieLens movies with ID mapping
        movies_with_tconst = movies.merge(id_mapping, on='movieId', how='left')
        self.logger.info(f"Merged {len(movies_with_tconst):,} movies with IMDb IDs")

        # Get set of relevant tconsts for filtering IMDb data
        relevant_tconsts = set(movies_with_tconst['tconst'].dropna())
        self.logger.info(f"Found {len(relevant_tconsts):,} unique tconst values")

        # Load IMDb data (filtered to relevant tconsts)
        title_basics = self.loader.load_imdb_title_basics(
            filter_movies_only=True,
            relevant_tconsts=relevant_tconsts
        )

        title_crew = self.loader.load_imdb_crew(relevant_tconsts=relevant_tconsts)

        # Merge with IMDb title basics
        merged = movies_with_tconst.merge(
            title_basics[['tconst', 'primaryTitle', 'startYear', 'runtimeMinutes', 'genres']],
            on='tconst',
            how='left',
            suffixes=('', '_imdb')
        )

        # Rename columns for clarity
        merged.rename(columns={
            'genres': 'genres_ml',
            'genres_imdb': 'genres_imdb',
            'startYear': 'year'
        }, inplace=True)

        # Merge with crew data
        merged = merged.merge(
            title_crew[['tconst', 'directors', 'writers']],
            on='tconst',
            how='left'
        )

        # Extract year from title for movies without IMDb year
        merged['title_year'] = merged['title'].str.extract(r'\((\d{4})\)$')[0]
        merged['year'] = merged['year'].fillna(pd.to_numeric(merged['title_year'], errors='coerce'))
        merged.drop('title_year', axis=1, inplace=True)

        # Rename director/writer columns
        merged.rename(columns={
            'directors': 'director_ids',
            'writers': 'writer_ids'
        }, inplace=True)

        # Get director and writer names
        merged = self._enrich_crew_names(merged)

        self.logger.info(f"Final merged dataset: {len(merged):,} movies with {merged.shape[1]} features")
        log_memory_usage("After merging metadata", self.logger)

        return merged

    def _enrich_crew_names(self, movies_df: pd.DataFrame) -> pd.DataFrame:
        """
        Enrich director and writer IDs with actual names.

        Args:
            movies_df: DataFrame with director_ids and writer_ids columns

        Returns:
            DataFrame with additional director_names and writer_names columns
        """
        self.logger.info("Enriching crew information with names...")

        # Extract all unique nconst values
        all_director_ids = set()
        all_writer_ids = set()

        for ids in movies_df['director_ids'].dropna():
            if pd.notna(ids) and ids != '\\N':
                all_director_ids.update(ids.split(','))

        for ids in movies_df['writer_ids'].dropna():
            if pd.notna(ids) and ids != '\\N':
                all_writer_ids.update(ids.split(','))

        relevant_nconsts = all_director_ids | all_writer_ids
        self.logger.info(f"Found {len(relevant_nconsts):,} unique crew members")

        if len(relevant_nconsts) == 0:
            movies_df['director_names'] = None
            movies_df['writer_names'] = None
            return movies_df

        # Load name data
        name_basics = self.loader.load_imdb_names(relevant_nconsts=relevant_nconsts)

        # Create nconst -> name mapping
        name_mapping = dict(zip(name_basics['nconst'], name_basics['primaryName']))

        # Map director IDs to names
        def map_ids_to_names(id_string):
            if pd.isna(id_string) or id_string == '\\N':
                return None
            ids = id_string.split(',')
            names = [name_mapping.get(id.strip(), 'Unknown') for id in ids]
            return ','.join(names)

        movies_df['director_names'] = movies_df['director_ids'].apply(map_ids_to_names)
        movies_df['writer_names'] = movies_df['writer_ids'].apply(map_ids_to_names)

        self.logger.info("Crew names enrichment completed")

        return movies_df

    def aggregate_genome_scores(self) -> pd.DataFrame:
        """
        Aggregate genome scores into wide format (movieId, 1128 tag features).

        Returns:
            DataFrame with shape (n_movies, 1128) containing genome tag scores
        """
        self.logger.info("Aggregating genome scores...")

        # Load genome tags to get tag IDs
        genome_tags = self.loader.load_genome_tags()
        n_tags = len(genome_tags)
        self.logger.info(f"Processing {n_tags} genome tags")

        # Load and aggregate genome scores in chunks
        all_scores = []
        for chunk in self.loader.load_genome_scores_chunked():
            all_scores.append(chunk)

        genome_scores = pd.concat(all_scores, ignore_index=True)
        self.logger.info(f"Loaded {len(genome_scores):,} genome score entries")

        # Pivot to wide format: rows=movieId, columns=tagId, values=relevance
        self.logger.info("Pivoting genome scores to wide format...")
        genome_wide = genome_scores.pivot(
            index='movieId',
            columns='tagId',
            values='relevance'
        )

        # Reset index to make movieId a column
        genome_wide.reset_index(inplace=True)

        # Rename columns: tag_1, tag_2, ..., tag_1128
        tag_columns = [f'tag_{i}' for i in range(1, n_tags + 1)]
        genome_wide.columns = ['movieId'] + tag_columns

        self.logger.info(f"Genome scores aggregated: {genome_wide.shape[0]:,} movies x {len(tag_columns)} tags")
        log_memory_usage("After aggregating genome scores", self.logger)

        return genome_wide
