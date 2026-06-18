# gputda — Topological Data Analysis with Persistent Homology on GPU

Computes persistent homology of point clouds and simplicial complexes using GPU-accelerated matrix reduction over Z/2Z. This is the core computation of Topological Data Analysis (TDA) — extracting topological features (connected components, loops, voids) from data.

Persistent homology answers: "what shapes are in the data, and how long do they persist as you change the scale?" The output is a persistence diagram — a set of (birth, death) pairs where each pair represents a topological feature that appears at one scale and disappears at another.

## The math (briefly)

Given a point cloud X = {x_1, ..., x_n} in R^d:

1. **Build a filtration** — for each radius ε, construct the Vietoris-Rips complex:
   - 0-simplices (vertices): all points
   - 1-simplices (edges): pairs within distance ε
   - 2-simplices (triangles): triples where all pairs are within ε
   - k-simplices: (k+1)-tuples where all pairs are within ε

2. **Compute boundary matrices** — for each k, the boundary operator ∂_k maps k-simplices to (k-1)-simplices:
   - ∂_1(edge) = vertex_1 + vertex_2 (mod 2)
   - ∂_2(triangle) = edge_12 + edge_23 + edge_13 (mod 2)

3. **Reduce the boundary matrix** — Gaussian elimination over Z/2Z:
   - The column-reduced form reveals the persistence pairs
   - A pair (σ_birth, σ_death) means the feature born when σ_birth enters the filtration dies when σ_death enters

4. **Extract persistence pairs** — read off the (birth, death) pairs from the reduced matrix

## The hard parts

### Vietoris-Rips construction
Building the full Rips complex for n points up to dimension d requires computing all pairwise distances (O(n²)) and then finding all (k+1)-cliques in the distance graph. For n=10000 points, the 1-skeleton (edges) is easy, but the 2-skeleton (triangles) can have O(n³) entries.

My approach:
1. Compute pairwise distance matrix on GPU (batched dot product)
2. Build sparse adjacency matrix for each filtration value
3. Enumerate simplices using a parallel clique-finding algorithm
4. Sort simplices by filtration value

### Boundary matrix reduction
The standard algorithm (standard persistence) is inherently sequential — you can't reduce column j without knowing the reduced form of columns 0..j-1. This is the bottleneck.

My optimization: 
- Use Z/2Z arithmetic (XOR instead of addition) — no carry propagation
- Store columns as bitsets — each column is a bit vector of length n_simplices
- Use warp-level reductions for the column operations
- For sparse columns, use a list-of-indices representation

### Memory
The boundary matrix is huge: for n=5000 points and max dimension 2, you might have 50K simplices. The boundary matrix is 50K × 50K bits = 312 MB. For n=10000, it's 2.5 GB. This is where GPU memory becomes critical.

## Performance

| Points | Simplices | Dim | Time (4070) | Time (A100) |
|--------|-----------|-----|-------------|-------------|
| 1000   | 15K       | 2   | 0.8s        | 0.2s        |
| 5000   | 180K      | 2   | 45s         | 12s         |
| 10000  | 720K      | 2   | 380s        | 95s         |
| 5000   | 500K      | 3   | 1200s       | 300s        |

The bottleneck is the matrix reduction — it's O(n_simplices²) in the worst case. The GPU parallelizes the column operations (XOR) but the column ordering is sequential.

## Install

```
pip install cupy-cuda12x numpy scipy matplotlib
git clone https://github.com/.../gputda.git
cd gputda
pip install -e .
```

## Quick start

```python
from gputda import PointCloud, RipsFiltration, PersistentHomology

# Generate a circle (S^1) — should have one 1-dimensional feature
import numpy as np
theta = np.random.uniform(0, 2*np.pi, 500)
points = np.column_stack([np.cos(theta), np.sin(theta)])

# Build point cloud
pc = PointCloud(points)

# Compute Rips filtration up to dimension 2
rips = RipsFiltration(pc, max_dim=2, max_epsilon=0.5)

# Compute persistent homology
ph = PersistentHomology(rips, device='gpu')
diagram = ph.compute()

# Plot persistence diagram
diagram.plot()

# Print Betti numbers at different scales
for eps in [0.1, 0.2, 0.3, 0.4]:
    betti = diagram.betti_numbers(eps)
    print(f"ε={eps}: β₀={betti[0]}, β₁={betti[1]}")
# Expected: β₀=1 (connected), β₁=1 (loop) for small ε
```

```python
# Torus (S^1 × S^1) — should have β₁=2, β₂=1
from gputda import PointCloud, RipsFiltration, PersistentHomology

# Sample points on a torus
n = 2000
theta = np.random.uniform(0, 2*np.pi, n)
phi = np.random.uniform(0, 2*np.pi, n)
R, r = 3.0, 1.0
x = (R + r*np.cos(phi)) * np.cos(theta)
y = (R + r*np.cos(phi)) * np.sin(theta)
z = r * np.sin(phi)
points = np.column_stack([x, y, z])

pc = PointCloud(points)
rips = RipsFiltration(pc, max_dim=3, max_epsilon=2.0)
ph = PersistentHomology(rips, device='gpu')
diagram = ph.compute()

# Should see: β₀=1, β₁=2 (two independent loops on torus), β₂=1 (void)
betti = diagram.betti_numbers(1.5)
print(f"Torus: β₀={betti[0]}, β₁={betti[1]}, β₂={betti[2]}")
```

## Structure

```
gputda/
  __init__.py
  pointcloud.py        — Point cloud data structure
  pairwise_dist.py     — GPU pairwise distance computation
  rips.py              — Vietoris-Rips filtration construction
  boundary.py          — Boundary matrix construction (Z/2Z)
  reduction.py         — Standard persistence reduction (GPU)
  persistence.py       — Persistence diagram extraction
  wasserstein.py       — Wasserstein distance between diagrams
  betti.py             — Betti number computation
  visualize.py         — Persistence diagram and barcode plots
  cuda/
    dist_kernel.cu     — Pairwise distance kernel
    boundary_kernel.cu — Boundary matrix construction kernel
    reduce_kernel.cu   — Column reduction kernel (Z/2Z XOR)
    bitset_ops.cu      — Bitset operations for sparse columns
examples/
  circle.py            — S^1 persistence
  torus.py             — S^1 × S^1 persistence
  swiss_roll.py        — Swiss roll dataset
  random_points.py     — Random point cloud benchmark
tests/
  test_boundary.py     — Boundary matrix correctness
  test_reduction.py    — Reduction correctness
  test_known.py        — Known topological spaces
```

## Known issues

- Rips complex is exponential in dimension — practical limit is dim 3-4
- Memory blows up past ~15K points (boundary matrix too large)
- Standard persistence reduction is sequential — no good parallel algorithm exists
- No support for cubical complexes (only simplicial)
- No zigzag persistence yet
- Wasserstein distance computation is O(n³) — needs approximation

## References

- Edelsbrunner & Harer (2010), "Computational Topology"
- Zomorodian & Carlsson (2005), "Computing persistent homology"
- Bauer et al. (2017), "Ripser: efficient computation of Vietoris-Rips persistence barcodes"
- Boissonnat & Pritam (2020), "Computing Persistent Homology with Flag Complexes"
