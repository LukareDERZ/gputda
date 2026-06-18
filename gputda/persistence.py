"""
persistence.py — Persistence diagram extraction and analysis

After reducing the boundary matrices, we extract persistence pairs
and build the persistence diagram.

A persistence diagram is a multiset of points (birth, death) in R²:
- Each point represents a topological feature
- Birth = filtration value when the feature appears
- Death = filtration value when it disappears
- Points near the diagonal (birth ≈ death) are "noise"
- Points far from the diagonal are "signal"

Key metrics:
- Persistence = death - birth (how long the feature lives)
- Betti numbers β_k(ε) = number of features alive at scale ε
- Wasserstein distance between diagrams (for comparing datasets)
"""

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


class PersistenceDiagram:
    """Persistence diagram: multiset of (birth, death) pairs."""

    def __init__(self, pairs, filtration_values):
        """
        Args:
            pairs: list of (birth_simplex_idx, death_simplex_idx) from reduction
            filtration_values: array of filtration value for each simplex
        """
        self.points = []
        self.infinite_points = []

        for birth_idx, death_idx in pairs:
            birth_val = filtration_values[birth_idx]
            if death_idx == -1:
                # Infinite persistence (feature never dies)
                self.infinite_points.append(birth_val)
            else:
                death_val = filtration_values[death_idx]
                self.points.append((birth_val, death_val))

        self.points = np.array(self.points) if self.points else np.zeros((0, 2))

    def __len__(self):
        return len(self.points) + len(self.infinite_points)

    def persistence(self):
        """Return persistence values (death - birth) for finite points."""
        if len(self.points) == 0:
            return np.array([])
        return self.points[:, 1] - self.points[:, 0]

    def betti_numbers(self, epsilon):
        """
        Compute Betti numbers at scale epsilon.

        β_k(ε) = number of features with birth <= ε < death
        """
        if len(self.points) == 0:
            return 0

        alive = np.sum((self.points[:, 0] <= epsilon) &
                       (self.points[:, 1] > epsilon))
        return int(alive)

    def most_persistent(self, n=10):
        """Return the n most persistent features."""
        pers = self.persistence()
        if len(pers) == 0:
            return []
        indices = np.argsort(pers)[::-1][:n]
        return [(self.points[i, 0], self.points[i, 1], pers[i])
                for i in indices]

    def plot(self, ax=None, title=None):
        """Plot the persistence diagram."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed, skipping plot")
            return

        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(6, 6))

        if len(self.points) > 0:
            ax.scatter(self.points[:, 0], self.points[:, 1],
                       c='blue', s=20, alpha=0.6, label='Finite')

        if self.infinite_points:
            max_val = np.max(self.points) if len(self.points) > 0 else 1.0
            for birth in self.infinite_points:
                ax.scatter(birth, max_val * 1.1, c='red', marker='^',
                           s=50, label='Infinite')

        # Diagonal
        if len(self.points) > 0:
            lo = min(self.points.min(), 0)
            hi = self.points.max() * 1.1
        else:
            lo, hi = 0, 1
        ax.plot([lo, hi], [lo, hi], 'k--', alpha=0.3)

        ax.set_xlabel('Birth')
        ax.set_ylabel('Death')
        ax.set_title(title or 'Persistence Diagram')
        ax.set_aspect('equal')

        return ax


class PersistentHomology:
    """
    Main persistent homology computation pipeline.

    Steps:
    1. Build Rips filtration
    2. Construct boundary matrices for each dimension
    3. Reduce boundary matrices (Z/2Z)
    4. Extract persistence pairs
    5. Build persistence diagrams
    """

    def __init__(self, filtration, device='cpu'):
        self.filtration = filtration
        self.device = device

    def compute(self):
        """
        Compute persistent homology for all dimensions.

        Returns: dict mapping dimension -> PersistenceDiagram
        """
        from gputda.reduction import reduce_boundary_matrix

        filt = self.filtration
        diagrams = {}

        # Get filtration values for all simplices
        filt_values = np.array([s.filtration_value for s in filt.simplices])

        for dim in range(1, filt.max_dim + 1):
            print(f"\nComputing H_{dim}...")

            # Get boundary matrix for dimension dim
            columns, n_rows, n_cols = filt.get_boundary_matrix(dim)

            if n_cols == 0:
                print(f"  No {dim}-simplices, skipping")
                diagrams[dim] = PersistenceDiagram([], filt_values)
                continue

            print(f"  Boundary matrix: {n_rows} x {n_cols}")

            # Reduce
            pairs = reduce_boundary_matrix(columns, n_rows, n_cols, self.device)

            # Build diagram
            diagrams[dim] = PersistenceDiagram(pairs, filt_values)
            print(f"  Found {len(diagrams[dim])} persistence pairs")

        # Also compute H_0 (connected components)
        # H_0 is special: all vertices are born at 0, die when connected
        print(f"\nComputing H_0...")
        columns_0, n_rows_0, n_cols_0 = filt.get_boundary_matrix(1)
        if n_cols_0 > 0:
            pairs_0 = reduce_boundary_matrix(columns_0, n_rows_0, n_cols_0, self.device)
            diagrams[0] = PersistenceDiagram(pairs_0, filt_values)
            print(f"  Found {len(diagrams[0])} persistence pairs")
        else:
            diagrams[0] = PersistenceDiagram([], filt_values)

        return diagrams

    def compute_wasserstein_distance(self, diagram1, diagram2, p=2):
        """
        Compute the p-Wasserstein distance between two persistence diagrams.

        W_p(D1, D2) = min_{η: D1→D2} (Σ |x - η(x)|^p)^(1/p)

        where η is a bijection (matching) between the diagrams.
        Points can be matched to the diagonal (birth=death) at cost
        equal to their persistence.

        This is an optimal transport problem. For p=2, it can be
        solved with the Hungarian algorithm (O(n³)) or approximated.
        """
        from scipy.optimize import linear_sum_assignment

        pts1 = diagram1.points
        pts2 = diagram2.points

        n1 = len(pts1)
        n2 = len(pts2)

        if n1 == 0 and n2 == 0:
            return 0.0

        # Cost matrix: |x - y|^p for all pairs
        # Plus diagonal matching costs
        n = max(n1, n2)
        cost = np.zeros((n, n))

        for i in range(n1):
            for j in range(n2):
                # L^p distance between points
                cost[i, j] = np.sum(np.abs(pts1[i] - pts2[j])**p)

        # Diagonal matching: cost of matching point to diagonal
        # = persistence (distance from diagonal)
        for i in range(n1):
            pers = pts1[i, 1] - pts1[i, 0]
            for j in range(n2, n):
                cost[i, j] = pers**p

        for j in range(n2):
            pers = pts2[j, 1] - pts2[j, 0]
            for i in range(n1, n):
                cost[i, j] = pers**p

        # Solve assignment problem
        row_ind, col_ind = linear_sum_assignment(cost)

        total_cost = cost[row_ind, col_ind].sum()
        return total_cost ** (1.0 / p)
