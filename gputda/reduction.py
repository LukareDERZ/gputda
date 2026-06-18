"""
reduction.py — Standard persistence matrix reduction

The core algorithm of persistent homology. Reduces the boundary
matrix column-by-column using Gaussian elimination over Z/2Z.

Input: boundary matrix D (as sparse columns)
Output: reduced matrix R and pivot array

Algorithm (standard persistence):
  for j = 0 to n_cols:
    while R[:, j] has a pivot that collides with an earlier column:
      i = lowest nonzero row of R[:, j]
      R[:, j] = R[:, j] XOR R[:, i]  (mod 2 addition = XOR)
    record the pivot of R[:, j]

The pivot is the lowest nonzero row index. Two columns are
"paired" when one column's reduction creates a new pivot.

Over Z/2Z, addition is XOR, which is very GPU-friendly:
- No carry propagation
- Bitwise operation on integers
- Can process 32 or 64 entries at once (bitset representation)

GPU optimization:
- Store columns as bitsets (uint32 or uint64 arrays)
- XOR is a single GPU instruction per word
- Process multiple columns in parallel (if independent)
- The bottleneck is the sequential column ordering

Memory layout:
- R: list of n_cols columns, each a bitset of n_rows bits
- For n_rows = 50K, each column is 50K/8 = 6.25 KB
- For n_cols = 50K, total memory = 50K * 6.25 KB = 312 MB
"""

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


class BoundaryMatrixReducer:
    """
    Reduces boundary matrices over Z/2Z to compute persistence pairs.

    The reduction is done column-by-column. For each column:
    1. Find the lowest nonzero row (pivot)
    2. If the pivot collides with a previously reduced column,
       XOR with that column to eliminate the pivot
    3. Repeat until no collision or the column becomes zero

    The persistence pairs are read from the final reduced matrix:
    - If column j has pivot i, then (i, j) is a persistence pair
    - If column j has no pivot (became zero), it represents a
      feature that never dies (infinite persistence)
    """

    def __init__(self, boundary_columns, n_rows, n_cols, device='cpu'):
        """
        Args:
            boundary_columns: list of n_cols lists, each containing
                              row indices of nonzero entries (sparse)
            n_rows: number of rows (simplices of dimension k-1)
            n_cols: number of columns (simplices of dimension k)
            device: 'cpu' or 'gpu'
        """
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.device = device
        self.xp = cp if device == 'gpu' else np

        # Convert to bitset representation
        # Each column is a bitset of n_rows bits
        # Pack into uint32 words: n_words = ceil(n_rows / 32)
        self.n_words = (n_rows + 31) // 32

        if device == 'gpu':
            self.R = cp.zeros((n_cols, self.n_words), dtype=cp.uint32)
        else:
            self.R = np.zeros((n_cols, self.n_words), dtype=np.uint32)

        # Fill in the boundary columns
        for j, col in enumerate(boundary_columns):
            for row_idx in col:
                word = row_idx // 32
                bit = row_idx % 32
                self.R[j, word] |= (1 << bit)

        # Pivot array: pivot[j] = lowest nonzero row of column j, or -1
        self.pivot = np.full(n_cols, -1, dtype=np.int32)

        # Reduced flag
        self.reduced = np.zeros(n_cols, dtype=bool)

    def _find_pivot(self, col_idx):
        """Find the lowest nonzero row in a column (highest bit)."""
        xp = self.xp
        col = self.R[col_idx]

        if self.device == 'gpu':
            col_np = col.get()
        else:
            col_np = col

        # Search from highest word to lowest
        for word_idx in range(self.n_words - 1, -1, -1):
            w = int(col_np[word_idx])
            if w != 0:
                # Find highest set bit
                bit = 31 - (w ^ (w - 1)).bit_length() + 1
                # Actually: highest bit = floor(log2(w))
                bit = w.bit_length() - 1
                return word_idx * 32 + bit

        return -1  # zero column

    def reduce(self):
        """
        Perform the full column reduction.

        Returns: list of (birth, death) persistence pairs
        """
        print(f"Reducing {self.n_cols} columns, {self.n_rows} rows...")

        # Pivot -> column index mapping
        pivot_to_col = {}

        persistence_pairs = []

        for j in range(self.n_cols):
            # Find pivot of column j
            p = self._find_pivot(j)

            # While pivot collides with a previous column
            while p != -1 and p in pivot_to_col:
                # XOR with the column that owns this pivot
                i = pivot_to_col[p]
                self._xor_columns(j, i)
                p = self._find_pivot(j)

            if p != -1:
                # Column j now has a unique pivot
                pivot_to_col[p] = j
                self.pivot[j] = p

                # This is a persistence pair: feature p dies when j enters
                persistence_pairs.append((p, j))
            else:
                # Column became zero — feature born at j never dies
                persistence_pairs.append((j, -1))  # -1 = infinite

            if (j + 1) % 1000 == 0:
                print(f"  reduced {j+1}/{self.n_cols} columns")

        print(f"Done: {len(persistence_pairs)} persistence pairs found")
        return persistence_pairs

    def _xor_columns(self, j, i):
        """XOR column j with column i: R[:, j] ^= R[:, i]."""
        xp = self.xp
        self.R[j] ^= self.R[i]


def reduce_boundary_matrix(boundary_columns, n_rows, n_cols, device='cpu'):
    """
    Convenience function to reduce a boundary matrix.

    Returns: list of (birth, death) persistence pairs
    """
    reducer = BoundaryMatrixReducer(boundary_columns, n_rows, n_cols, device)
    return reducer.reduce()
