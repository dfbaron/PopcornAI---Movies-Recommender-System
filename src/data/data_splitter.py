"""
Data splitter module for PopcornAI recommender system.
Creates train/test splits for model evaluation.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple


class DataSplitter:
    """Splits data for training and evaluation."""

    def __init__(self, ratings_df: pd.DataFrame, random_state: int = 42):
        """
        Initialize data splitter.

        Args:
            ratings_df: Ratings DataFrame with columns [userId, movieId, rating, timestamp]
            random_state: Random seed for reproducibility
        """
        self.ratings = ratings_df.copy()
        self.random_state = random_state
        self.logger = logging.getLogger(self.__class__.__name__)
        np.random.seed(random_state)

    def temporal_split(self, test_ratio: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split based on timestamp (most recent ratings = test).

        Args:
            test_ratio: Fraction of data for test set

        Returns:
            train_df, test_df
        """
        self.logger.info(f"Performing temporal split (test_ratio={test_ratio})...")

        # Sort by timestamp
        sorted_ratings = self.ratings.sort_values('timestamp')

        # Calculate split point
        split_idx = int(len(sorted_ratings) * (1 - test_ratio))

        train_df = sorted_ratings.iloc[:split_idx].copy()
        test_df = sorted_ratings.iloc[split_idx:].copy()

        self.logger.info(f"Train: {len(train_df):,} ratings, Test: {len(test_df):,} ratings")

        return train_df, test_df

    def random_split(self, test_ratio: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Simple random split.

        Args:
            test_ratio: Fraction of data for test set

        Returns:
            train_df, test_df
        """
        self.logger.info(f"Performing random split (test_ratio={test_ratio})...")

        # Shuffle ratings
        shuffled_ratings = self.ratings.sample(frac=1, random_state=self.random_state)

        # Calculate split point
        split_idx = int(len(shuffled_ratings) * (1 - test_ratio))

        train_df = shuffled_ratings.iloc[:split_idx].copy()
        test_df = shuffled_ratings.iloc[split_idx:].copy()

        self.logger.info(f"Train: {len(train_df):,} ratings, Test: {len(test_df):,} ratings")

        return train_df, test_df

    def user_stratified_split(
        self,
        test_ratio: float = 0.2,
        min_test_items_per_user: int = 1
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Stratified split ensuring each user has items in both train and test.

        Args:
            test_ratio: Target fraction of data for test set
            min_test_items_per_user: Minimum test items per user

        Returns:
            train_df, test_df
        """
        self.logger.info(f"Performing user-stratified split (test_ratio={test_ratio})...")

        train_data = []
        test_data = []

        # Group by user
        grouped = self.ratings.groupby('userId')

        for user_id, user_ratings in grouped:
            n_ratings = len(user_ratings)

            # Sort by timestamp (most recent = test)
            user_ratings_sorted = user_ratings.sort_values('timestamp')

            # Calculate number of test items for this user
            n_test = max(min_test_items_per_user, int(n_ratings * test_ratio))
            n_test = min(n_test, n_ratings - 1)  # Ensure at least 1 training item

            # Split
            user_train = user_ratings_sorted.iloc[:-n_test]
            user_test = user_ratings_sorted.iloc[-n_test:]

            train_data.append(user_train)
            test_data.append(user_test)

        train_df = pd.concat(train_data, ignore_index=True)
        test_df = pd.concat(test_data, ignore_index=True)

        actual_test_ratio = len(test_df) / (len(train_df) + len(test_df))

        self.logger.info(f"Train: {len(train_df):,} ratings, Test: {len(test_df):,} ratings")
        self.logger.info(f"Actual test ratio: {actual_test_ratio:.3f}")
        self.logger.info(f"All {grouped.ngroups:,} users present in both train and test")

        return train_df, test_df

    def leave_one_out_split(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Leave-one-out split: Last item per user goes to test set.

        Returns:
            train_df, test_df
        """
        self.logger.info("Performing leave-one-out split...")

        train_data = []
        test_data = []

        # Group by user
        grouped = self.ratings.groupby('userId')

        for user_id, user_ratings in grouped:
            # Sort by timestamp
            user_ratings_sorted = user_ratings.sort_values('timestamp')

            # Last item = test
            user_train = user_ratings_sorted.iloc[:-1]
            user_test = user_ratings_sorted.iloc[-1:]

            if len(user_train) > 0:
                train_data.append(user_train)
                test_data.append(user_test)

        train_df = pd.concat(train_data, ignore_index=True)
        test_df = pd.concat(test_data, ignore_index=True)

        self.logger.info(f"Train: {len(train_df):,} ratings, Test: {len(test_df):,} ratings")

        return train_df, test_df
