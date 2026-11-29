"""Train-only RBF Kernel PCA, ridge pre-image, and a same-width linear PCA."""

import numpy as np


def _squared_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_norm = np.einsum("ij,ij->i", left, left)
    right_norm = np.einsum("ij,ij->i", right, right)
    distance = left_norm[:, None] + right_norm[None, :] - 2 * (left @ right.T)
    return np.maximum(distance, 0.0)


def _rbf(left: np.ndarray, right: np.ndarray, gamma: float) -> np.ndarray:
    return np.exp(-gamma * _squared_distances(left, right))


def reconstruct(
    train: np.ndarray,
    holdout: np.ndarray,
    n_components: int,
    gamma: float,
    inverse_alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit both models on train and return their holdout maps in the input dB scale."""
    mean = train.mean(axis=0)
    train_centered, holdout_centered = train - mean, holdout - mean

    # Center K with the empirical feature-space mean of the training panels.
    kernel = _rbf(train_centered, train_centered, gamma)
    np.fill_diagonal(kernel, 1.0)
    kernel_mean = kernel.mean(axis=0)
    grand_mean = kernel_mean.mean()
    centered_kernel = kernel - kernel_mean[None, :] - kernel_mean[:, None] + grand_mean
    eigenvalues, eigenvectors = np.linalg.eigh(centered_kernel)
    eigenvalues = eigenvalues[-n_components:][::-1]
    tolerance = np.finfo(float).eps * len(train) * max(1.0, eigenvalues[0])
    if eigenvalues[-1] <= tolerance:
        raise ValueError("训练核矩阵的有效秩小于压缩维数，请减小压缩维数或调整 γ。")
    projection = eigenvectors[:, -n_components:][:, ::-1] / np.sqrt(eigenvalues)
    train_codes = centered_kernel @ projection
    cross_kernel = _rbf(holdout_centered, train_centered, gamma)
    centered_cross = cross_kernel - cross_kernel.mean(axis=1, keepdims=True) - kernel_mean + grand_mean
    holdout_codes = centered_cross @ projection

    # Fit the approximate pre-image from training codes. The latent kernel uses
    # the reciprocal median positive squared distance between training codes.
    code_distances = _squared_distances(train_codes, train_codes)
    pairwise = code_distances[np.triu_indices(len(train), k=1)]
    positive_distances = pairwise[pairwise > tolerance]
    if not positive_distances.size:
        raise ValueError("训练面板在压缩空间中的距离不足以拟合逆映射。")
    inverse_gamma = 1.0 / np.median(positive_distances)
    inverse_kernel = np.exp(-inverse_gamma * code_distances)
    np.fill_diagonal(inverse_kernel, 1.0 + inverse_alpha)
    weights = np.linalg.solve(inverse_kernel, train_centered)
    reconstructed = _rbf(holdout_codes, train_codes, inverse_gamma) @ weights + mean

    _, singular_values, basis = np.linalg.svd(train_centered, full_matrices=False)
    linear_tolerance = np.finfo(float).eps * max(train.shape) * singular_values[0]
    # Unused coordinates carry zeros when the training data has lower linear rank.
    linear_components = basis[singular_values > linear_tolerance][:n_components]
    baseline = (holdout_centered @ linear_components.T) @ linear_components + mean
    return reconstructed, baseline
