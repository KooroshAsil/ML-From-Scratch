import numpy as np 
import matplotlib.pyplot as plt


def is_positive_definite(mat, tol=1e-12):
    mat = np.array(mat, dtype=float)
    n, m = mat.shape
    if n != m:
        raise ValueError("Matrix must be square")
    if not np.allclose(mat, mat.T, atol=tol):
        return False

    eigen_vals = np.linalg.eigvalsh(mat)
    return bool(np.all(eigen_vals > tol))


def is_positive_semidefinite(mat, tol=1e-12):
    mat = np.array(mat, dtype=float)
    n, m = mat.shape
    if n != m:
        raise ValueError("Matrix must be square")
    if not np.allclose(mat, mat.T, atol=tol):
        return False

    eigen_vals = np.linalg.eigvalsh(mat)
    return bool(np.all(eigen_vals >= -tol))


def kernel(x, u, kernel_type="linear", p=2, c=0, lamb=1, sigma=1):
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)

    if kernel_type == "linear":
        return float(np.dot(x, u))

    if kernel_type == "poly":
        if c < 0 or lamb <= 0 or p < 1 or int(p) != p:
            raise ValueError("Invalid polynomial kernel parameters.")
        return float((c + lamb * np.dot(x, u)) ** p)

    if kernel_type == "rbf":
        if sigma <= 0:
            raise ValueError("Sigma must be positive.")
        return float(np.exp(-np.sum((x - u) ** 2) / (2 * sigma**2)))
    
    if kernel_type == "laplacian":
        if sigma <= 0:
            raise ValueError("Sigma must be positive.")
        return float(np.exp(-(np.sum(np.abs(x-u))/sigma)))
    
    if kernel_type == "cosine":
        denom = np.linalg.norm(x) * np.linalg.norm(u)
        return np.dot(x, u) / denom if denom > 0 else 0.0
    
    if kernel_type == "sigmoid":
        if lamb<= 0:
            raise ValueError("lamb must be positive.")
        return np.tanh(lamb * np.dot(x, u) + c)
    
    raise ValueError("Unknown kernel type.")


def gram_matrix(X, kernel_type="linear", p=2, c=0, lamb=1, sigma=1):
    return np.array([
        [kernel(x, u, kernel_type, p, c, lamb, sigma) for u in X]
        for x in X
    ], dtype=float)
    
    