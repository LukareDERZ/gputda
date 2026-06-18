"""
pointcloud.py — Point cloud data structure

A point cloud is just a collection of points in R^d.
Stored as a (n, d) array. The main operations are:
- Pairwise distance computation (GPU-accelerated)
- Neighbor queries (k-nearest, epsilon-ball)
"""

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


class PointCloud:
    def __init__(self, points, device='cpu'):
        """
        Args:
            points: (n, d) numpy array of point coordinates
            device: 'cpu' or 'gpu'
        """
        self.device = device
        xp = cp if device == 'gpu' else np

        if isinstance(points, np.ndarray):
            self.points = xp.array(points, dtype=xp.float32)
        else:
            self.points = points.astype(xp.float32)

        self.n = self.points.shape[0]
        self.d = self.points.shape[1] if self.points.ndim > 1 else 1

    def pairwise_distances(self):
        """
        Compute all pairwise distances between points.

        Returns: (n, n) distance matrix

        Uses the identity: |x_i - x_j|² = |x_i|² + |x_j|² - 2 x_i · x_j
        This avoids the O(n² d) nested loop — instead we do:
        1. Compute |x_i|² for all i: O(nd)
        2. Compute x · x^T via matrix multiply: O(n² d) but BLAS-optimized
        3. Combine: O(n²)
        """
        xp = cp if self.device == 'gpu' else np

        # |x_i|² for each point
        sq_norms = xp.sum(self.points**2, axis=1)  # (n,)

        # |x_i - x_j|² = |x_i|² + |x_j|² - 2 x_i · x_j
        dist_sq = sq_norms[:, None] + sq_norms[None, :] - \
                  2 * self.points @ self.points.T

        # Numerical safety
        dist_sq = xp.maximum(dist_sq, 0.0)

        return xp.sqrt(dist_sq)

    def epsilon_ball(self, epsilon):
        """
        Find all pairs within distance epsilon.

        Returns: list of (i, j) pairs with i < j and d(x_i, x_j) <= epsilon
        """
        dist = self.pairwise_distances()
        xp = cp if self.device == 'gpu' else np

        # Find pairs (upper triangle only)
        mask = (dist <= epsilon) & (dist > 0)
        # Only upper triangle (i < j)
        triu_mask = xp.triu(mask, k=1)

        if self.device == 'gpu':
            indices = cp.where(triu_mask)
            pairs = cp.column_stack(indices).get()
        else:
            indices = np.where(triu_mask)
            pairs = np.column_stack(indices)

        return pairs

    def to_gpu(self):
        if self.device == 'gpu':
            return self
        return PointCloud(self.points.get(), device='gpu')

    def to_cpu(self):
        if self.device == 'cpu':
            return self
        return PointCloud(self.points.get(), device='cpu')

    def __len__(self):
        return self.n

    def __repr__(self):
        return f"PointCloud({self.n} points in R^{self.d}, device={self.device})"
