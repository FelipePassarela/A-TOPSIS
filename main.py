import numpy as np

import topsis


def main():
    decision_matrix = np.array(
        [
            [15, 6, 25000, 7],
            [12, 7, 35000, 7],
            [10, 9, 55000, 8],
        ]
    )
    weights = np.array([0.3, 0.05, 0.6, 0.05])
    criteria = ["c", "b", "c", "b"]
    scores, ranked_indices = topsis.topsis(decision_matrix, criteria, weights=weights)

    print("Topsis Scores:", scores)
    print("Ranked Indices:", ranked_indices)


if __name__ == "__main__":
    main()
