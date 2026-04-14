from pathlib import Path

import numpy as np

import topsis


def atopsis_from_csv(
    mean_path: Path,
    std_path: Path,
    params_path: Path,
    output_path: Path,
) -> None:
    """Run A-TOPSIS using data from CSV files and save results to a CSV file.

    Parameters
    ----------
    mean_path : Path
        Path to the CSV file containing the mean decision matrix.
    std_path : Path
        Path to the CSV file containing the standard deviation decision matrix.
    params_path : Path
        Path to the CSV file containing the parameters (criteria types).
    output_path : Path
        Path to save the output CSV file with scores and rankings.
    """
    mean_matrix = np.loadtxt(mean_path, delimiter=",", skiprows=1, dtype=str)
    std_matrix = np.loadtxt(std_path, delimiter=",", skiprows=1, dtype=str)
    params = np.loadtxt(params_path, delimiter=",", skiprows=1, dtype=str)

    options_names = mean_matrix[:, 0]
    mean_matrix = mean_matrix[:, 1:].astype(float)
    std_matrix = std_matrix[:, 1:].astype(float)

    mean_criterion = params[params[:, 0] == "avg_tipo", 1][0].lower()
    std_criterion = params[params[:, 0] == "std_tipo", 1][0].lower()
    mean_weight = float(params[params[:, 0] == "avg_peso", 1][0])
    std_weight = float(params[params[:, 0] == "std_peso", 1][0])

    scores, ranked_indices = topsis.atopsis(
        mean_matrix=mean_matrix,
        std_matrix=std_matrix,
        mean_criterion=mean_criterion,
        std_criterion=std_criterion,
        weights=np.array([mean_weight, std_weight]),
        sorted=False,
    )

    ranked_options = options_names[ranked_indices]
    scores_fmt = [f"{s:.2f}".rstrip("0").rstrip(".") for s in scores]
    output_data = np.column_stack((ranked_options, scores_fmt))
    np.savetxt(
        output_path,
        output_data,
        delimiter=",",
        fmt="%s",
        header="Algorithms,Coef",
        comments="",
    )

    print(f"Results saved to {output_path}")
