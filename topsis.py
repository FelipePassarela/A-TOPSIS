import numpy as np


def topsis(
    d_matrix: np.ndarray,
    criteria: list[str],
    weights: np.ndarray | None = None,
    sorted: bool = True,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Score options based on closeness to ideal solution.

    Parameters
    ----------
    d_matrix : np.ndarray
        Decision matrix where rows are options and columns are criteria.
    criteria : list[str]
        List of criteria types ('c' for cost, 'b' for benefit)
    weights : np.ndarray | None, optional
        Weights for each criterion. Equally weighted if None, by default None
    sorted : bool, optional
        Whether to return scores sorted in descending order, by default True
    normalize : bool, optional
        Whether to normalize the decision matrix before processing, by default True

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Tuple of (scores, ranked_indices) where scores are the closeness to ideal \
        solution and ranked_indices are the indices of options sorted by score in \
        descending order if sorted is True, otherwise in original order.
    """
    if weights is None:
        weights = np.ones(d_matrix.shape[1]) / d_matrix.shape[1]

    validate_topsis_inputs(d_matrix, weights, criteria)

    normalized_matrix = (
        d_matrix / np.linalg.norm(d_matrix, axis=0) if normalize else d_matrix
    )
    weighted_matrix = normalized_matrix * weights

    column_mins = np.min(weighted_matrix, axis=0)
    column_maxs = np.max(weighted_matrix, axis=0)
    is_cost = np.array([c == "c" for c in criteria])

    ideal_solution = np.where(is_cost, column_mins, column_maxs)
    bad_solution = np.where(is_cost, column_maxs, column_mins)

    # could be optimized by avoiding sqrt and using squared distances (dot product)
    ideal_dist = np.linalg.norm(weighted_matrix - ideal_solution, axis=1)
    bad_dist = np.linalg.norm(weighted_matrix - bad_solution, axis=1)
    denominator = bad_dist + ideal_dist

    closeness = np.divide(
        bad_dist,
        denominator,
        out=np.zeros_like(bad_dist, dtype=float),
        where=denominator != 0,
    )
    ranked_indices = (
        np.argsort(closeness)[::-1] if sorted else np.arange(len(closeness))
    )
    closeness = closeness[ranked_indices]

    return closeness, ranked_indices


def validate_topsis_inputs(
    d_matrix: np.ndarray, weights: np.ndarray, criteria: list[str]
) -> None:
    """Validate inputs for the TOPSIS method.

    Parameters
    ----------
    d_matrix : np.ndarray
        Decision matrix where rows are options and columns are criteria.
    weights : np.ndarray
        Weights for each criterion.
    criteria : list[str]
        List of criteria types ('c' for cost, 'b' for benefit).

    Raises
    ------
    ValueError
        If the decision matrix is empty.
    ValueError
        If the weights are not a 1D array with the same length as the number of \
        criteria.
    ValueError
        If the weights do not sum to 1.
    ValueError
        If the criteria list does not have the same length as the \
        number of criteria in the decision matrix.
    ValueError
        If any criterion type is not 'c' or 'b'.
    """
    decision_is_empty = d_matrix.size == 0
    weight_is_vector = weights.shape == (d_matrix.shape[1],)
    weights_sum_to_one = np.isclose(weights.sum(), 1.0)
    is_criteria_len_valid = len(criteria) == d_matrix.shape[1]
    are_criteria_valid = all(c in ("c", "b") for c in criteria)

    if decision_is_empty:
        raise ValueError("Decision matrix cannot be empty.")

    if not weight_is_vector:
        raise ValueError(
            "Weights must be a 1D array with the same length as the number of criteria."
        )
    if not weights_sum_to_one:
        raise ValueError("Weights must sum to 1.")

    if not is_criteria_len_valid:
        raise ValueError(
            "Criteria list must have the same length as the number of criteria in the "
            "decision matrix."
        )
    if not are_criteria_valid:
        raise ValueError("Criteria must be 'c' for cost or 'b' for benefit.")


def atopsis(
    mean_matrix: np.ndarray,
    std_matrix: np.ndarray,
    mean_criterion: str,
    std_criterion: str = "c",
    weights: np.ndarray | None = None,
    sorted: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Score options based on closeness to ideal solution using mean and std.

    Parameters
    ----------
    mean_matrix : np.ndarray
        Matrix of mean values where rows are options and columns are criteria.
    std_matrix : np.ndarray
        Matrix of standard deviation values where rows are options and columns are \
        criteria.
    mean_criterion : str
        Type of the mean criterion ('c' for cost, 'b' for benefit). This will be \
        applied to all columns of the mean matrix.
    std_criterion : str, optional
        Type of the standard deviation criterion ('c' for cost, 'b' for benefit). This \
        will be applied to all columns of the std matrix. By default 'c'.
    weights : np.ndarray | None, optional
        Weights for mean and std criteria. If None, they are equally weighted, by \
        default None
    sorted : bool, optional
        Whether to sort the results by score in descending order, by default True

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Tuple of (scores, ranked_indices) where scores are the closeness to ideal \
        solution and ranked_indices are the indices of options sorted by score in \
        descending order if sorted is True, otherwise in original order.
    """
    if weights is None:
        weights = np.array([0.5, 0.5])

    mean_criteria = [mean_criterion] * mean_matrix.shape[1]
    std_criteria = [std_criterion] * std_matrix.shape[1]
    mean_scores, _ = topsis(
        mean_matrix, criteria=mean_criteria, normalize=False, sorted=False
    )
    std_scores, _ = topsis(
        std_matrix, criteria=std_criteria, normalize=False, sorted=False
    )

    aggr_matrix = np.column_stack((mean_scores, std_scores))
    # higher TOPSIS score is always better regardless of original criterion type
    aggr_criteria = ["b", "b"]

    return topsis(
        aggr_matrix,
        criteria=aggr_criteria,
        normalize=False,
        weights=weights,
        sorted=sorted,
    )
