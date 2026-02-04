"""
Evaluation metrics module for PopcornAI recommender system.
Implements standard recommendation evaluation metrics.
"""

import numpy as np
import itertools
from typing import List, Set, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error, ndcg_score


def rmse(predictions: List[Tuple[float, float]]) -> float:
    """
    Root Mean Squared Error for rating prediction.

    Args:
        predictions: List of (true_rating, predicted_rating) tuples

    Returns:
        RMSE score
    """
    y_true = [true for true, pred in predictions]
    y_pred = [pred for true, pred in predictions]
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mae(predictions: List[Tuple[float, float]]) -> float:
    """
    Mean Absolute Error for rating prediction.

    Args:
        predictions: List of (true_rating, predicted_rating) tuples

    Returns:
        MAE score
    """
    y_true = [true for true, pred in predictions]
    y_pred = [pred for true, pred in predictions]
    return mean_absolute_error(y_true, y_pred)


def precision_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """
    Precision@K: Fraction of top-K recommendations that are relevant.

    Args:
        recommended: List of recommended item IDs (ordered by score)
        relevant: Set of relevant item IDs
        k: Number of top recommendations to consider

    Returns:
        Precision@K score (0.0 to 1.0)
    """
    if k <= 0:
        return 0.0

    top_k = recommended[:k]
    relevant_in_top_k = len(set(top_k) & relevant)

    return relevant_in_top_k / k


def recall_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """
    Recall@K: Fraction of relevant items found in top-K.

    Args:
        recommended: List of recommended item IDs (ordered by score)
        relevant: Set of relevant item IDs
        k: Number of top recommendations to consider

    Returns:
        Recall@K score (0.0 to 1.0)
    """
    if len(relevant) == 0:
        return 0.0

    top_k = recommended[:k]
    relevant_in_top_k = len(set(top_k) & relevant)

    return relevant_in_top_k / len(relevant)


def f1_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """
    F1@K: Harmonic mean of Precision@K and Recall@K.

    Args:
        recommended: List of recommended item IDs (ordered by score)
        relevant: Set of relevant item IDs
        k: Number of top recommendations to consider

    Returns:
        F1@K score (0.0 to 1.0)
    """
    precision = precision_at_k(recommended, relevant, k)
    recall = recall_at_k(recommended, relevant, k)

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)


def ndcg_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain@K.

    Args:
        recommended: List of recommended item IDs (ordered by score)
        relevant: Set of relevant item IDs
        k: Number of top recommendations to consider

    Returns:
        NDCG@K score (0.0 to 1.0)
    """
    top_k = recommended[:k]

    # Create relevance scores (1 if relevant, 0 otherwise)
    relevance = [1 if item in relevant else 0 for item in top_k]

    if sum(relevance) == 0:
        return 0.0

    # Ideal ranking (all relevant items first)
    ideal_relevance = sorted(relevance, reverse=True)

    # Calculate NDCG using sklearn
    try:
        return ndcg_score([ideal_relevance], [relevance])
    except:
        # Fallback to manual calculation
        return _manual_ndcg(relevance, ideal_relevance)


def _manual_ndcg(relevance: List[int], ideal_relevance: List[int]) -> float:
    """
    Manual NDCG calculation (fallback).

    Args:
        relevance: Relevance scores for recommendations
        ideal_relevance: Ideal relevance scores

    Returns:
        NDCG score
    """
    def dcg(rel_scores):
        return sum([
            (2**rel - 1) / np.log2(i + 2)
            for i, rel in enumerate(rel_scores)
        ])

    dcg_score = dcg(relevance)
    idcg_score = dcg(ideal_relevance)

    if idcg_score == 0:
        return 0.0

    return dcg_score / idcg_score


def hit_rate_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
    """
    Hit Rate@K: Binary indicator if at least one relevant item is in top-K.

    Args:
        recommended: List of recommended item IDs (ordered by score)
        relevant: Set of relevant item IDs
        k: Number of top recommendations to consider

    Returns:
        1.0 if there's a hit, 0.0 otherwise
    """
    top_k = set(recommended[:k])
    return 1.0 if (top_k & relevant) else 0.0


def mean_average_precision(recommended: List[int], relevant: Set[int], k: int) -> float:
    """
    Mean Average Precision@K.

    Args:
        recommended: List of recommended item IDs (ordered by score)
        relevant: Set of relevant item IDs
        k: Number of top recommendations to consider

    Returns:
        MAP@K score (0.0 to 1.0)
    """
    if len(relevant) == 0:
        return 0.0

    top_k = recommended[:k]
    score = 0.0
    num_hits = 0

    for i, item in enumerate(top_k, 1):
        if item in relevant:
            num_hits += 1
            score += num_hits / i

    return score / min(len(relevant), k)


def coverage(all_recommendations: List[List[int]], catalog_size: int) -> float:
    """
    Catalog coverage: Fraction of catalog items that appear in any recommendation.

    Args:
        all_recommendations: List of recommendation lists
        catalog_size: Total number of items in catalog

    Returns:
        Coverage score (0.0 to 1.0)
    """
    if catalog_size == 0:
        return 0.0

    recommended_items = set()
    for rec_list in all_recommendations:
        recommended_items.update(rec_list)

    return len(recommended_items) / catalog_size


def diversity(recommendations: List[List[int]], similarity_matrix: np.ndarray) -> float:
    """
    Intra-list diversity: Average dissimilarity between recommended items.

    Args:
        recommendations: List of recommendation lists
        similarity_matrix: Pairwise similarity matrix between items

    Returns:
        Average diversity score (0.0 to 1.0)
    """
    diversities = []

    for rec_list in recommendations:
        if len(rec_list) < 2:
            continue

        pairs = list(itertools.combinations(rec_list, 2))
        if pairs:
            dissimilarities = [1 - similarity_matrix[i, j] for i, j in pairs]
            diversities.append(np.mean(dissimilarities))

    return np.mean(diversities) if diversities else 0.0


def novelty(recommendations: List[List[int]], item_popularity: dict) -> float:
    """
    Novelty: Average unexpectedness of recommendations.

    Args:
        recommendations: List of recommendation lists
        item_popularity: Dictionary mapping item_id -> popularity score

    Returns:
        Average novelty score
    """
    novelties = []

    for rec_list in recommendations:
        rec_novelties = []
        for item_id in rec_list:
            popularity = item_popularity.get(item_id, 0.0)
            if popularity > 0:
                # Novelty is inverse of popularity (log scale)
                rec_novelties.append(-np.log2(popularity + 1e-10))

        if rec_novelties:
            novelties.append(np.mean(rec_novelties))

    return np.mean(novelties) if novelties else 0.0


def mrr(recommended: List[int], relevant: Set[int]) -> float:
    """
    Mean Reciprocal Rank: Reciprocal of rank of first relevant item.

    Args:
        recommended: List of recommended item IDs (ordered by score)
        relevant: Set of relevant item IDs

    Returns:
        MRR score
    """
    for i, item in enumerate(recommended, 1):
        if item in relevant:
            return 1.0 / i

    return 0.0
