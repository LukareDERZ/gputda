"""
rips.py — Vietoris-Rips filtration construction

The Vietoris-Rips complex VR(X, ε) on a point cloud X at scale ε:
- 0-simplices: all points
- 1-simplices: edges between points within distance ε
- 2-simplices: triangles where all 3 edges exist
- k-simplices: (k+1)-cliques in the distance graph

The filtration is the sequence of Rips complexes as ε increases
from 0 to ∞. Each simplex enters the filtration at the distance
where it first appears.

Construction:
1. Compute pairwise distances (O(n²), GPU-accelerated)
2. For each ε, build the adjacency graph
3. Enumerate cliques (k-simplices) using parallel algorithms
4. Sort simplices by filtration value

The clique enumeration is the hard part. For dimension 2,
we need all triangles in the graph. This can be done by:
- For each edge (i,j), find common neighbors of i and j
- Each common neighbor k gives a triangle (i,j,k)

For higher dimensions, we need higher-order cliques which
is NP-hard in general (maximum clique problem). But for
small dimensions (2-3) and moderate n, it's tractable.
"""

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


class Simplex:
    """A simplex is an ordered tuple of vertices with a filtration value."""

    def __init__(self, vertices, filtration_value):
        self.vertices = tuple(sorted(vertices))
        self.dim = len(vertices) - 1
        self.filtration_value = filtration_value

    def __eq__(self, other):
        return self.vertices == other.vertices

    def __hash__(self):
        return hash(self.vertices)

    def __lt__(self, other):
        if self.filtration_value != other.filtration_value:
            return self.filtration_value < other.filtration_value
        return self.vertices < other.vertices

    def __repr__(self):
        return f"Simplex({self.vertices}, f={self.filtration_value:.4f})"


class RipsFiltration:
    """
    Vietoris-Rips filtration of a point cloud.

    Builds simplices up to dimension max_dim with filtration
    values up to max_epsilon.
    """

    def __init__(self, pointcloud, max_dim=2, max_epsilon=None):
        self.pc = pointcloud
        self.max_dim = max_dim
        self.n = pointcloud.n

        # Compute pairwise distances
        self.dist_matrix = pointcloud.pairwise_distances()

        if max_epsilon is None:
            # Default: use median distance
            dist_np = self.dist_matrix.get() if pointcloud.device == 'gpu' else self.dist_matrix
            upper = dist_np[np.triu_indices(self.n, k=1)]
            self.max_epsilon = float(np.median(upper)) * 2
        else:
            self.max_epsilon = max_epsilon

        # Build filtration
        self.simplices = []
        self._build()

    def _build(self):
        """Build the Rips filtration."""
        dist_np = self.dist_matrix.get() if self.pc.device == 'gpu' else self.dist_matrix
        n = self.n

        # 0-simplices (vertices): enter at epsilon=0
        for i in range(n):
            self.simplices.append(Simplex([i], 0.0))

        # 1-simplices (edges): enter at distance
        edges = []
        for i in range(n):
            for j in range(i+1, n):
                d = dist_np[i, j]
                if d <= self.max_epsilon:
                    s = Simplex([i, j], d)
                    self.simplices.append(s)
                    edges.append((i, j, d))

        # Build adjacency for efficient clique finding
        # adj[i] = set of neighbors j with j > i
        adj = [set() for _ in range(n)]
        for i, j, d in edges:
            adj[i].add(j)

        # 2-simplices (triangles): find common neighbors
        if self.max_dim >= 2:
            for i, j, d_edge in edges:
                # Common neighbors of i and j (that are > j for ordering)
                common = adj[i] & adj[j]
                for k in common:
                    # Filtration value = max of the 3 edge distances
                    d_ik = dist_np[i, k]
                    d_jk = dist_np[j, k]
                    f_val = max(d_edge, d_ik, d_jk)
                    if f_val <= self.max_epsilon:
                        self.simplices.append(Simplex([i, j, k], f_val))

        # 3-simplices (tetrahedra): find 4-cliques
        if self.max_dim >= 3:
            # Build triangles list
            triangles = [s for s in self.simplices if s.dim == 2]
            # For each triangle, check if there's a common neighbor
            for tri in triangles:
                i, j, k = tri.vertices
                # Common neighbors of i, j, k that are > k
                common = adj[i] & adj[j] & adj[k]
                # Only those > k to avoid duplicates
                common = {m for m in common if m > k}
                for m in common:
                    d_im = dist_np[i, m]
                    d_jm = dist_np[j, m]
                    d_km = dist_np[k, m]
                    f_val = max(tri.filtration_value, d_im, d_jm, d_km)
                    if f_val <= self.max_epsilon:
                        self.simplices.append(Simplex([i, j, k, m], f_val))

        # Sort by filtration value
        self.simplices.sort()

        # Create index mapping
        self.simplex_to_idx = {s.vertices: idx for idx, s in enumerate(self.simplices)}

        print(f"Rips filtration: {self.n} vertices, "
              f"{len(self.simplices)} simplices, "
              f"max_dim={self.max_dim}, max_eps={self.max_epsilon:.3f}")

    def n_simplices(self, dim=None):
        """Count simplices of given dimension."""
        if dim is None:
            return len(self.simplices)
        return sum(1 for s in self.simplices if s.dim == dim)

    def get_boundary_matrix(self, dim):
        """
        Construct the boundary matrix ∂_dim.

        ∂_k maps k-simplices to (k-1)-simplices.
        For Z/2Z coefficients: ∂(σ) = sum of faces of σ (mod 2).

        The matrix is stored as a list of columns (each column is a bitset
        of which (k-1)-simplices are in the boundary).

        Shape: (n_{k-1}, n_k)
        """
        # Get simplices of dimension dim and dim-1
        k_simplices = [s for s in self.simplices if s.dim == dim]
        km1_simplices = [s for s in self.simplices if s.dim == dim - 1]

        n_rows = len(km1_simplices)
        n_cols = len(k_simplices)

        # Map (dim-1)-simplex vertices to column index
        km1_idx = {s.vertices: i for i, s in enumerate(km1_simplices)}

        # Build boundary matrix as sparse columns
        # Each column is a list of row indices where the entry is 1
        columns = []
        for s in k_simplices:
            faces = self._get_faces(s)
            col = []
            for face in faces:
                if face in km1_idx:
                    col.append(km1_idx[face])
            columns.append(sorted(col))

        return columns, n_rows, n_cols

    def _get_faces(self, simplex):
        """Get all (dim-1)-faces of a simplex."""
        vertices = simplex.vertices
        faces = []
        for i in range(len(vertices)):
            face = vertices[:i] + vertices[i+1:]
            faces.append(face)
        return faces
