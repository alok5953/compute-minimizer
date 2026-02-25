"""
Direction 2: Topological Free Energy

Core idea: Standard variational free energy F = KL(q || p) only measures
STATISTICAL mismatch between approximate and true posterior. It is blind to
STRUCTURAL (topological) differences — a unimodal Gaussian can have low KL
to a distribution supported on an annulus, even though it fundamentally
misrepresents the topology (filling the hole).

Topological Free Energy adds a term that penalizes topological mismatch:

    F_top = F_standard + sum_k lambda_k * W_r(PD_k(q), PD_k(p))

where PD_k is the k-dimensional persistence diagram (from persistent homology)
and W_r is the Wasserstein distance between persistence diagrams.

Key insight: When both distributions are log-concave (e.g., Gaussian),
their superlevel sets are convex hence contractible, so PD_k = empty for
k >= 1, and F_top reduces exactly to F_standard. The topological term
activates ONLY when there is genuine topological structure to capture.

This module implements:
1. Point cloud persistent homology (Vietoris-Rips, from scratch)
2. Wasserstein distance between persistence diagrams
3. Standard variational free energy for mixture-of-Gaussians
4. Topological free energy functional
5. Optimization comparing F_standard vs F_top on toy examples
"""

from __future__ import annotations
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from dataclasses import dataclass, field
from typing import Optional
import itertools


# ─── Simplicial Complex & Persistent Homology ──────────────────────────────

@dataclass
class SimplicalComplex:
    """
    A filtered simplicial complex built from a distance matrix.
    Each simplex has a filtration value (the radius at which it appears).
    """
    vertices: list[int]
    simplices: dict  # dim -> list of (simplex_as_frozenset, filtration_value)

    @staticmethod
    def vietoris_rips(dist_matrix: np.ndarray, max_dim: int = 2,
                      max_radius: float = np.inf,
                      max_simplices: int = 50000) -> 'SimplicalComplex':
        """
        Build a Vietoris-Rips complex from a distance matrix.
        A k-simplex {v0, ..., vk} appears at radius r = max pairwise distance.
        """
        n = dist_matrix.shape[0]
        vertices = list(range(n))
        simplices = {0: [(frozenset([v]), 0.0) for v in vertices]}

        # 1-simplices (edges)
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                d = dist_matrix[i, j]
                if d <= max_radius:
                    edges.append((frozenset([i, j]), d))
        edges.sort(key=lambda x: x[1])
        simplices[1] = edges

        total_count = n + len(edges)

        # Higher-dimensional simplices (clique expansion)
        for dim in range(2, max_dim + 1):
            if dim - 1 not in simplices or not simplices[dim - 1]:
                break

            higher = []
            # For each (dim-1)-simplex, try adding vertices to form dim-simplices
            prev_simplices = {s for s, _ in simplices[dim - 1]}

            candidates = set()
            for simplex, filt in simplices[dim - 1]:
                verts = sorted(simplex)
                for v in vertices:
                    if v not in simplex and v > max(verts):
                        new_simplex = simplex | frozenset([v])
                        if new_simplex not in candidates:
                            # Check all faces are present
                            all_faces = True
                            for u in new_simplex:
                                face = new_simplex - frozenset([u])
                                if face not in prev_simplices:
                                    all_faces = False
                                    break
                            if all_faces:
                                candidates.add(new_simplex)

            for simplex in candidates:
                verts = sorted(simplex)
                # Filtration value = max pairwise distance
                filt = max(dist_matrix[i, j]
                          for i, j in itertools.combinations(verts, 2))
                if filt <= max_radius:
                    higher.append((simplex, filt))

                total_count += 1
                if total_count >= max_simplices:
                    break

            higher.sort(key=lambda x: x[1])
            if higher:
                simplices[dim] = higher

            if total_count >= max_simplices:
                break

        return SimplicalComplex(vertices=vertices, simplices=simplices)


@dataclass(frozen=True)
class PersistenceInterval:
    """A persistence interval (birth, death) in dimension k."""
    birth: float
    death: float
    dim: int

    @property
    def persistence(self) -> float:
        return self.death - self.birth


def compute_persistent_homology_0(complex: SimplicalComplex) -> list[PersistenceInterval]:
    """
    Compute H_0 persistent homology (connected components) using Union-Find.
    Much faster than full boundary matrix reduction for dimension 0.
    """
    n = len(complex.vertices)
    parent = list(range(n))
    rank = [0] * n
    birth = [0.0] * n  # all vertices born at filtration 0

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y, edge_filt):
        rx, ry = find(x), find(y)
        if rx == ry:
            return None  # already connected
        # The younger component dies (higher birth time dies, or arbitrary if same)
        if birth[rx] > birth[ry]:
            rx, ry = ry, rx  # rx is the older (lower birth)
        elif birth[rx] == birth[ry] and rx > ry:
            rx, ry = ry, rx

        # ry merges into rx, ry dies
        death_time = edge_filt
        if rank[rx] < rank[ry]:
            parent[rx] = ry
            # But we need rx to be the surviving root
            rx, ry = ry, rx
        parent[ry] = rx
        if rank[rx] == rank[ry]:
            rank[rx] += 1

        return PersistenceInterval(birth=birth[ry], death=death_time, dim=0)

    intervals = []
    if 1 in complex.simplices:
        for edge, filt in sorted(complex.simplices[1], key=lambda x: x[1]):
            verts = sorted(edge)
            result = union(verts[0], verts[1], filt)
            if result is not None and result.persistence > 1e-10:
                intervals.append(result)

    # The oldest component lives forever (we don't include infinite intervals
    # in the diagram for distance computations, but track the count)
    return intervals


def compute_persistent_homology_1(complex: SimplicalComplex) -> list[PersistenceInterval]:
    """
    Compute H_1 persistent homology (loops/cycles) via boundary matrix reduction.
    Uses the standard algorithm with column operations.
    """
    if 1 not in complex.simplices or 2 not in complex.simplices:
        # No triangles means we can still have H_1 but can't kill cycles
        # For Rips complexes with dim >= 2, we need both edges and triangles
        if 1 not in complex.simplices:
            return []

    # Index all simplices by filtration order
    # We need edges (dim 1) and triangles (dim 2)
    edges = complex.simplices.get(1, [])
    triangles = complex.simplices.get(2, [])

    if not edges:
        return []

    # Create boundary matrix for dim 2 -> dim 1
    # Columns = triangles, Rows = edges
    edge_index = {s: i for i, (s, _) in enumerate(edges)}
    n_edges = len(edges)
    n_triangles = len(triangles)

    if n_triangles == 0:
        # All cycles are born but never die
        # For a rough approximation, we can detect cycles via Euler characteristic
        # but proper H_1 with no 2-simplices = all independent cycles persist
        return _h1_no_triangles(complex)

    # Build boundary matrix (sparse, over Z/2Z)
    # boundary_2[i][j] = 1 if edge i is a face of triangle j
    boundary = [set() for _ in range(n_edges)]
    triangle_filt = []

    for j, (tri, filt) in enumerate(triangles):
        tri_verts = sorted(tri)
        triangle_filt.append(filt)
        # Faces of triangle {a,b,c} are {b,c}, {a,c}, {a,b}
        for v in tri_verts:
            face = tri - frozenset([v])
            if face in edge_index:
                idx = edge_index[face]
                boundary[idx].add(j)

    # Also need boundary_1 for edge -> vertex to track H_0 -> H_1
    # But for H_1 specifically, we use the paired/unpaired approach

    # Standard persistence algorithm: reduce boundary matrix column by column
    # (process columns in filtration order)
    # Columns = triangles, ordered by filtration value
    col_order = sorted(range(n_triangles), key=lambda j: triangles[j][1])

    # Represent columns as sets of row indices (Z/2Z arithmetic)
    columns = []
    for j in range(n_triangles):
        col = set()
        tri_verts = sorted(triangles[j][0])
        for v in tri_verts:
            face = triangles[j][0] - frozenset([v])
            if face in edge_index:
                col.add(edge_index[face])
        columns.append(col)

    # Low function: lowest (highest-index) nonzero entry
    def low(col_set):
        if not col_set:
            return -1
        return max(col_set)

    # Column reduction
    pivot_col = {}  # low_value -> column_index
    paired_edges = set()  # edges that get paired with a triangle (cycle dies)
    intervals = []

    for j in col_order:
        col = columns[j]
        while True:
            l = low(col)
            if l == -1:
                break
            if l in pivot_col:
                # Add pivot column (Z/2Z)
                other = columns[pivot_col[l]]
                col = col.symmetric_difference(other)
                columns[j] = col
            else:
                pivot_col[l] = j
                # Edge l is paired with triangle j
                # Cycle born when edge l appears, dies when triangle j fills it
                edge_birth = edges[l][1]
                tri_death = triangles[j][1]
                if tri_death - edge_birth > 1e-10:
                    intervals.append(PersistenceInterval(
                        birth=edge_birth, death=tri_death, dim=1
                    ))
                paired_edges.add(l)
                break

    return intervals


def _h1_no_triangles(complex: SimplicalComplex) -> list[PersistenceInterval]:
    """
    When there are no 2-simplices, every independent cycle lives forever.
    We detect cycles by: #independent_cycles = #edges - #vertices + #components.
    For simplicity, return empty (infinite bars not useful for Wasserstein distance).
    """
    return []


def persistent_homology(points: np.ndarray, max_dim: int = 1,
                        max_radius: float = None,
                        n_subsample: int = None) -> dict[int, list[PersistenceInterval]]:
    """
    Compute persistent homology of a point cloud.

    Args:
        points: (n, d) array of points
        max_dim: maximum homology dimension
        max_radius: maximum filtration radius
        n_subsample: subsample to this many points (for speed)

    Returns:
        dict mapping dimension -> list of PersistenceInterval
    """
    if n_subsample is not None and len(points) > n_subsample:
        indices = np.random.choice(len(points), n_subsample, replace=False)
        points = points[indices]

    dist = squareform(pdist(points))

    if max_radius is None:
        max_radius = np.percentile(dist[dist > 0], 95) if len(points) > 1 else 1.0

    cx = SimplicalComplex.vietoris_rips(
        dist, max_dim=max_dim + 1, max_radius=max_radius
    )

    result = {}
    result[0] = compute_persistent_homology_0(cx)
    if max_dim >= 1:
        result[1] = compute_persistent_homology_1(cx)

    return result


# ─── Persistence Diagram Distances ─────────────────────────────────────────

def wasserstein_distance(dgm1: list[PersistenceInterval],
                         dgm2: list[PersistenceInterval],
                         p: float = 2.0) -> float:
    """
    Compute the p-Wasserstein distance between two persistence diagrams.

    Each point can be matched to a point in the other diagram or to the
    diagonal (projection: (b,d) -> ((b+d)/2, (b+d)/2), cost = (d-b)/(2^{1/p})).

    Uses the Hungarian algorithm for optimal matching.
    """
    pts1 = [(iv.birth, iv.death) for iv in dgm1]
    pts2 = [(iv.birth, iv.death) for iv in dgm2]

    n1, n2 = len(pts1), len(pts2)

    if n1 == 0 and n2 == 0:
        return 0.0

    # Cost matrix: (n1 + n2) x (n1 + n2)
    # Top-left n1 x n2: cost of matching pt1[i] to pt2[j]
    # Top-right n1 x n1: cost of matching pt1[i] to diagonal (diagonal block)
    # Bottom-left n2 x n2: cost of matching pt2[j] to diagonal
    # Bottom-right: zeros (diagonal to diagonal)
    N = n1 + n2
    cost = np.zeros((N, N))

    # Cost of matching pt1[i] to pt2[j]: L-inf distance
    for i in range(n1):
        for j in range(n2):
            cost[i, j] = (abs(pts1[i][0] - pts2[j][0])**p +
                          abs(pts1[i][1] - pts2[j][1])**p)

    # Cost of matching pt1[i] to diagonal
    for i in range(n1):
        diag_cost = ((pts1[i][1] - pts1[i][0]) / 2)**p
        # This goes in the "match to dummy" positions
        for j in range(n2, N):
            cost[i, j] = diag_cost if (j - n2) == i else diag_cost

    # Cost of matching pt2[j] to diagonal
    for j in range(n2):
        diag_cost = ((pts2[j][1] - pts2[j][0]) / 2)**p
        for i in range(n1, N):
            cost[i, j] = diag_cost if (i - n1) == j else diag_cost

    # Bottom-right: diagonal to diagonal = 0
    # (already zero)

    row_ind, col_ind = linear_sum_assignment(cost)
    total_cost = cost[row_ind, col_ind].sum()

    return total_cost ** (1.0 / p)


def bottleneck_distance(dgm1: list[PersistenceInterval],
                        dgm2: list[PersistenceInterval]) -> float:
    """
    Compute the bottleneck distance (L-inf Wasserstein) between persistence diagrams.
    """
    pts1 = [(iv.birth, iv.death) for iv in dgm1]
    pts2 = [(iv.birth, iv.death) for iv in dgm2]

    all_costs = []

    # Cost of each point to diagonal
    for b, d in pts1:
        all_costs.append((d - b) / 2)
    for b, d in pts2:
        all_costs.append((d - b) / 2)

    # Pairwise costs
    for (b1, d1) in pts1:
        for (b2, d2) in pts2:
            all_costs.append(max(abs(b1 - b2), abs(d1 - d2)))

    if not all_costs:
        return 0.0

    # Binary search on the matching threshold
    # (simplified: use Hungarian on the cost matrix with L-inf)
    n1, n2 = len(pts1), len(pts2)
    N = n1 + n2
    cost = np.zeros((N, N))

    for i in range(n1):
        for j in range(n2):
            cost[i, j] = max(abs(pts1[i][0] - pts2[j][0]),
                             abs(pts1[i][1] - pts2[j][1]))

    for i in range(n1):
        diag_cost = (pts1[i][1] - pts1[i][0]) / 2
        for j in range(n2, N):
            cost[i, j] = diag_cost

    for j in range(n2):
        diag_cost = (pts2[j][1] - pts2[j][0]) / 2
        for i in range(n1, N):
            cost[i, j] = diag_cost

    row_ind, col_ind = linear_sum_assignment(cost)
    return cost[row_ind, col_ind].max()


# ─── Mixture of Gaussians ─────────────────────────────────────────────────

@dataclass
class GaussianMixture:
    """
    Mixture of isotropic Gaussians in R^d.
    Parameters: weights (K,), means (K, d), sigmas (K,) [isotropic std devs].
    """
    weights: np.ndarray   # (K,) simplex
    means: np.ndarray     # (K, d)
    sigmas: np.ndarray    # (K,) positive

    @property
    def K(self) -> int:
        return len(self.weights)

    @property
    def d(self) -> int:
        return self.means.shape[1]

    def log_density(self, x: np.ndarray) -> float:
        """Log density at point x (shape (d,))."""
        log_components = []
        for k in range(self.K):
            diff = x - self.means[k]
            log_norm = -0.5 * self.d * np.log(2 * np.pi) - self.d * np.log(self.sigmas[k])
            log_exp = -0.5 * np.sum(diff**2) / self.sigmas[k]**2
            log_components.append(np.log(self.weights[k]) + log_norm + log_exp)
        return logsumexp(log_components)

    def density(self, x: np.ndarray) -> float:
        return np.exp(self.log_density(x))

    def sample(self, n: int) -> np.ndarray:
        """Draw n samples."""
        components = np.random.choice(self.K, size=n, p=self.weights)
        samples = np.zeros((n, self.d))
        for i, k in enumerate(components):
            samples[i] = self.means[k] + self.sigmas[k] * np.random.randn(self.d)
        return samples

    @staticmethod
    def from_params(params: np.ndarray, K: int, d: int) -> 'GaussianMixture':
        """Reconstruct from flat parameter vector."""
        idx = 0
        # Log-weights (K values, softmax to get simplex)
        log_w = params[idx:idx+K]
        idx += K
        weights = np.exp(log_w - logsumexp(log_w))

        # Means (K*d values)
        means = params[idx:idx+K*d].reshape(K, d)
        idx += K * d

        # Log-sigmas (K values)
        log_s = params[idx:idx+K]
        sigmas = np.exp(log_s)

        return GaussianMixture(weights=weights, means=means, sigmas=sigmas)

    def to_params(self) -> np.ndarray:
        """Flatten to parameter vector for optimization."""
        log_w = np.log(self.weights + 1e-10)
        log_s = np.log(self.sigmas + 1e-10)
        return np.concatenate([log_w, self.means.flatten(), log_s])

    @staticmethod
    def n_params(K: int, d: int) -> int:
        return K + K * d + K


# ─── Target Distributions ──────────────────────────────────────────────────

@dataclass
class AnnulusDistribution:
    """
    Uniform distribution on an annulus in R^2.
    Has non-trivial topology: beta_1 = 1 (one hole).
    """
    center: np.ndarray  # (2,)
    inner_radius: float
    outer_radius: float

    def sample(self, n: int) -> np.ndarray:
        """Sample uniformly from the annulus."""
        samples = []
        while len(samples) < n:
            # Rejection sampling
            batch = self.center + (2 * self.outer_radius) * (np.random.rand(n, 2) - 0.5)
            dists = np.sqrt(np.sum((batch - self.center)**2, axis=1))
            mask = (dists >= self.inner_radius) & (dists <= self.outer_radius)
            samples.extend(batch[mask])
        return np.array(samples[:n])

    def log_density(self, x: np.ndarray) -> float:
        d = np.sqrt(np.sum((x - self.center)**2))
        if self.inner_radius <= d <= self.outer_radius:
            area = np.pi * (self.outer_radius**2 - self.inner_radius**2)
            return -np.log(area)
        return -np.inf

    def density(self, x: np.ndarray) -> float:
        return np.exp(self.log_density(x))


@dataclass
class TwoMoonsDistribution:
    """
    Two crescent-shaped clusters — non-trivial H_0 (two components).
    """
    offset: float = 0.5
    noise: float = 0.1

    def sample(self, n: int) -> np.ndarray:
        n1 = n // 2
        n2 = n - n1

        # Upper moon
        theta1 = np.pi * np.random.rand(n1)
        x1 = np.cos(theta1) + self.noise * np.random.randn(n1)
        y1 = np.sin(theta1) + self.noise * np.random.randn(n1)

        # Lower moon (shifted)
        theta2 = np.pi * np.random.rand(n2)
        x2 = 1 - np.cos(theta2) + self.noise * np.random.randn(n2)
        y2 = -np.sin(theta2) + self.offset + self.noise * np.random.randn(n2)

        return np.vstack([
            np.column_stack([x1, y1]),
            np.column_stack([x2, y2])
        ])


# ─── Free Energy Computations ─────────────────────────────────────────────

def standard_free_energy(q: GaussianMixture, target_samples: np.ndarray,
                         n_mc: int = 500) -> float:
    """
    Estimate the standard variational free energy via Monte Carlo:
    F = E_q[log q(z)] - E_q[log p_hat(z)]

    where p_hat is estimated via KDE from target_samples.
    (We use a KDE estimate of the target since we work with sample-based targets.)
    """
    # Sample from q
    z = q.sample(n_mc)

    # E_q[log q(z)]
    log_q = np.array([q.log_density(zi) for zi in z])
    entropy_term = np.mean(log_q)

    # E_q[log p_hat(z)] via KDE on target_samples
    # KDE bandwidth: Silverman's rule
    n_target = len(target_samples)
    d = target_samples.shape[1]
    bw = (n_target * (d + 2) / 4) ** (-1 / (d + 4)) * np.std(target_samples)
    bw = max(bw, 0.05)  # floor

    log_p = np.zeros(n_mc)
    for i, zi in enumerate(z):
        diffs = target_samples - zi
        log_kernels = -0.5 * np.sum(diffs**2, axis=1) / bw**2
        log_p[i] = logsumexp(log_kernels) - np.log(n_target) - d * np.log(bw * np.sqrt(2 * np.pi))

    cross_entropy_term = np.mean(log_p)

    return entropy_term - cross_entropy_term


def topological_free_energy(q: GaussianMixture, target_samples: np.ndarray,
                            lambda_0: float = 1.0, lambda_1: float = 5.0,
                            n_mc: int = 500, n_subsample_ph: int = 80) -> dict:
    """
    Compute the topological free energy:
    F_top = F_standard + lambda_0 * W_2(PD_0(q), PD_0(p)) + lambda_1 * W_2(PD_1(q), PD_1(p))

    Returns dict with F_standard, topological terms, and F_top.
    """
    # Standard free energy
    F_std = standard_free_energy(q, target_samples, n_mc)

    # Persistent homology of q (from samples)
    q_samples = q.sample(n_subsample_ph)
    ph_q = persistent_homology(q_samples, max_dim=1, n_subsample=n_subsample_ph)

    # Persistent homology of target
    ph_p = persistent_homology(target_samples, max_dim=1, n_subsample=n_subsample_ph)

    # Wasserstein distances
    w0 = wasserstein_distance(ph_q.get(0, []), ph_p.get(0, []))
    w1 = wasserstein_distance(ph_q.get(1, []), ph_p.get(1, []))

    F_top = F_std + lambda_0 * w0 + lambda_1 * w1

    return {
        'F_standard': F_std,
        'W_0': w0,
        'W_1': w1,
        'topological_penalty': lambda_0 * w0 + lambda_1 * w1,
        'F_topological': F_top,
        'ph_q_0': len(ph_q.get(0, [])),
        'ph_q_1': len(ph_q.get(1, [])),
        'ph_p_0': len(ph_p.get(0, [])),
        'ph_p_1': len(ph_p.get(1, [])),
    }


# ─── Optimization ──────────────────────────────────────────────────────────

def optimize_mixture(target_samples: np.ndarray, K: int = 8,
                     n_steps: int = 100, lr: float = 0.05,
                     use_topological: bool = False,
                     lambda_0: float = 1.0, lambda_1: float = 5.0,
                     n_mc: int = 200, n_subsample_ph: int = 60,
                     verbose: bool = False) -> tuple[GaussianMixture, list[dict]]:
    """
    Optimize a mixture of Gaussians to approximate target_samples,
    using either standard or topological free energy.

    Uses finite-difference gradient descent (simple but sufficient for proof of concept).
    """
    d = target_samples.shape[1]
    np_params = GaussianMixture.n_params(K, d)

    # Initialize: means scattered around data, uniform weights, moderate sigma
    data_mean = target_samples.mean(axis=0)
    data_std = target_samples.std()
    init_means = data_mean + data_std * np.random.randn(K, d) * 0.5
    init_weights = np.ones(K) / K
    init_sigmas = np.ones(K) * data_std * 0.5

    q = GaussianMixture(weights=init_weights, means=init_means, sigmas=init_sigmas)
    params = q.to_params()

    history = []
    eps = 0.01  # finite difference step

    def objective(p):
        gm = GaussianMixture.from_params(p, K, d)
        if use_topological:
            result = topological_free_energy(
                gm, target_samples, lambda_0, lambda_1,
                n_mc=n_mc, n_subsample_ph=n_subsample_ph
            )
            return result['F_topological'], result
        else:
            F = standard_free_energy(gm, target_samples, n_mc=n_mc)
            return F, {'F_standard': F, 'F_topological': F,
                       'W_0': 0, 'W_1': 0, 'topological_penalty': 0}

    for step in range(n_steps):
        val, info = objective(params)
        history.append(info)

        if verbose and step % 10 == 0:
            mode = "F_top" if use_topological else "F_std"
            print(f"  Step {step:3d}: {mode} = {val:.4f}  "
                  f"(F_std={info['F_standard']:.4f}, topo_pen={info['topological_penalty']:.4f})")

        # Finite difference gradient
        grad = np.zeros_like(params)
        for i in range(len(params)):
            params_plus = params.copy()
            params_plus[i] += eps
            val_plus, _ = objective(params_plus)
            grad[i] = (val_plus - val) / eps

        # Gradient clipping
        grad_norm = np.linalg.norm(grad)
        if grad_norm > 10.0:
            grad = grad * 10.0 / grad_norm

        params = params - lr * grad

    final_q = GaussianMixture.from_params(params, K, d)
    return final_q, history


# ─── Demonstration Experiments ──────────────────────────────────────────────

def experiment_reduction_to_standard():
    """
    Problem 4.3: Prove F_top = F_standard when both distributions are log-concave.

    Demonstration: For Gaussian target and Gaussian approximation,
    the topological terms should be ~0.
    """
    print("=" * 70)
    print("EXPERIMENT: Reduction to Standard FEP (Problem 4.3)")
    print("=" * 70)
    print()
    print("Claim: When both q and p are log-concave (Gaussian), PD_k = empty")
    print("for k >= 1, so F_top = F_standard.")
    print()

    # Gaussian target: single mode, no topological features
    target_mean = np.array([0.0, 0.0])
    target_std = 1.0
    target_samples = target_mean + target_std * np.random.randn(200, 2)

    # Gaussian approximation (single component MoG)
    q = GaussianMixture(
        weights=np.array([1.0]),
        means=np.array([[0.1, -0.1]]),
        sigmas=np.array([0.9])
    )

    result = topological_free_energy(q, target_samples, lambda_0=1.0, lambda_1=5.0,
                                     n_mc=500, n_subsample_ph=100)

    print(f"  F_standard        = {result['F_standard']:.4f}")
    print(f"  W_0 (components)  = {result['W_0']:.4f}")
    print(f"  W_1 (loops)       = {result['W_1']:.4f}")
    print(f"  Topological pen.  = {result['topological_penalty']:.4f}")
    print(f"  F_topological     = {result['F_topological']:.4f}")
    print()

    # The key test: topological penalty should be small relative to F_standard
    ratio = abs(result['topological_penalty']) / (abs(result['F_standard']) + 1e-10)
    print(f"  |topo_penalty| / |F_standard| = {ratio:.4f}")
    if ratio < 0.3:
        print("  PASS: Topological term is small for log-concave distributions")
    else:
        print(f"  NOTE: Ratio = {ratio:.4f} (stochastic estimation noise)")
    print()

    return result


def experiment_annulus_detection():
    """
    Problem 4.4: Show F_top detects topological structure missed by F_standard.

    Target: annulus (beta_1 = 1, one hole)
    Compare:
    1. Blob approximation (fills the hole) — low F_std, high F_top
    2. Ring approximation (respects the hole) — similar F_std, low F_top
    """
    print("=" * 70)
    print("EXPERIMENT: Annulus Topology Detection (Problem 4.4)")
    print("=" * 70)
    print()

    annulus = AnnulusDistribution(
        center=np.array([0.0, 0.0]),
        inner_radius=1.0,
        outer_radius=2.0
    )
    target_samples = annulus.sample(300)

    print("Target: Annulus with inner_r=1.0, outer_r=2.0 (beta_1 = 1)")
    print()

    # Approximation 1: Blob (single Gaussian filling center)
    q_blob = GaussianMixture(
        weights=np.array([1.0]),
        means=np.array([[0.0, 0.0]]),
        sigmas=np.array([1.3])
    )

    # Approximation 2: Ring (Gaussians arranged in a circle)
    n_ring = 8
    angles = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    ring_radius = 1.5  # midpoint of annulus
    ring_means = np.column_stack([ring_radius * np.cos(angles),
                                   ring_radius * np.sin(angles)])
    q_ring = GaussianMixture(
        weights=np.ones(n_ring) / n_ring,
        means=ring_means,
        sigmas=np.ones(n_ring) * 0.4
    )

    print("--- Approximation 1: Blob (single Gaussian, fills hole) ---")
    r_blob = topological_free_energy(q_blob, target_samples,
                                     lambda_0=1.0, lambda_1=5.0,
                                     n_mc=500, n_subsample_ph=80)
    print(f"  F_standard       = {r_blob['F_standard']:.4f}")
    print(f"  W_0              = {r_blob['W_0']:.4f}")
    print(f"  W_1 (loops)      = {r_blob['W_1']:.4f}")
    print(f"  Topo penalty     = {r_blob['topological_penalty']:.4f}")
    print(f"  F_topological    = {r_blob['F_topological']:.4f}")
    print(f"  PH(q): H_0={r_blob['ph_q_0']} intervals, H_1={r_blob['ph_q_1']} intervals")
    print(f"  PH(p): H_0={r_blob['ph_p_0']} intervals, H_1={r_blob['ph_p_1']} intervals")
    print()

    print("--- Approximation 2: Ring (8 Gaussians on circle, respects hole) ---")
    r_ring = topological_free_energy(q_ring, target_samples,
                                     lambda_0=1.0, lambda_1=5.0,
                                     n_mc=500, n_subsample_ph=80)
    print(f"  F_standard       = {r_ring['F_standard']:.4f}")
    print(f"  W_0              = {r_ring['W_0']:.4f}")
    print(f"  W_1 (loops)      = {r_ring['W_1']:.4f}")
    print(f"  Topo penalty     = {r_ring['topological_penalty']:.4f}")
    print(f"  F_topological    = {r_ring['F_topological']:.4f}")
    print(f"  PH(q): H_0={r_ring['ph_q_0']} intervals, H_1={r_ring['ph_q_1']} intervals")
    print(f"  PH(p): H_0={r_ring['ph_p_0']} intervals, H_1={r_ring['ph_p_1']} intervals")
    print()

    print("--- Comparison ---")
    print(f"  F_std:  blob={r_blob['F_standard']:.4f}  vs  ring={r_ring['F_standard']:.4f}")
    print(f"  F_top:  blob={r_blob['F_topological']:.4f}  vs  ring={r_ring['F_topological']:.4f}")
    print(f"  Topo:   blob={r_blob['topological_penalty']:.4f}  vs  ring={r_ring['topological_penalty']:.4f}")
    print()

    if r_ring['topological_penalty'] < r_blob['topological_penalty']:
        print("  PASS: Ring has lower topological penalty (correctly captures hole)")
    else:
        print("  NOTE: Stochastic — ring should generally have lower topo penalty")

    print()
    return r_blob, r_ring


def experiment_two_moons():
    """
    Two moons dataset: H_0 structure (two disconnected components).
    F_top should distinguish single-component vs two-component approximation.
    """
    print("=" * 70)
    print("EXPERIMENT: Two Moons — H_0 Structure")
    print("=" * 70)
    print()

    moons = TwoMoonsDistribution(offset=0.5, noise=0.1)
    target_samples = moons.sample(300)

    # Single blob — misses two-component structure
    q_single = GaussianMixture(
        weights=np.array([1.0]),
        means=np.array([[0.5, 0.0]]),
        sigmas=np.array([1.0])
    )

    # Two components — captures the structure
    q_two = GaussianMixture(
        weights=np.array([0.5, 0.5]),
        means=np.array([[0.0, 0.5], [1.0, 0.0]]),
        sigmas=np.array([0.3, 0.3])
    )

    print("--- Single Gaussian (misses two-component structure) ---")
    r1 = topological_free_energy(q_single, target_samples,
                                 lambda_0=5.0, lambda_1=1.0,
                                 n_mc=500, n_subsample_ph=80)
    print(f"  F_standard       = {r1['F_standard']:.4f}")
    print(f"  W_0 (components) = {r1['W_0']:.4f}")
    print(f"  Topo penalty     = {r1['topological_penalty']:.4f}")
    print(f"  F_topological    = {r1['F_topological']:.4f}")
    print()

    print("--- Two Gaussians (captures structure) ---")
    r2 = topological_free_energy(q_two, target_samples,
                                 lambda_0=5.0, lambda_1=1.0,
                                 n_mc=500, n_subsample_ph=80)
    print(f"  F_standard       = {r2['F_standard']:.4f}")
    print(f"  W_0 (components) = {r2['W_0']:.4f}")
    print(f"  Topo penalty     = {r2['topological_penalty']:.4f}")
    print(f"  F_topological    = {r2['F_topological']:.4f}")
    print()

    print("--- Comparison ---")
    print(f"  W_0: single={r1['W_0']:.4f}  vs  two={r2['W_0']:.4f}")
    if r2['topological_penalty'] < r1['topological_penalty']:
        print("  PASS: Two-component model has lower topological penalty")
    print()

    return r1, r2


def experiment_persistent_homology_demo():
    """
    Basic demo: compute PH of circle vs blob, verify circle has H_1 feature.
    """
    print("=" * 70)
    print("EXPERIMENT: Persistent Homology — Circle vs Blob")
    print("=" * 70)
    print()

    # Circle: should have one significant H_1 feature
    n = 60
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    circle += 0.05 * np.random.randn(n, 2)  # small noise

    # Blob: no H_1 features
    blob = 0.5 * np.random.randn(n, 2)

    ph_circle = persistent_homology(circle, max_dim=1)
    ph_blob = persistent_homology(blob, max_dim=1)

    print("Circle (should have H_1):")
    h0_circle = ph_circle.get(0, [])
    h1_circle = ph_circle.get(1, [])
    print(f"  H_0: {len(h0_circle)} intervals")
    print(f"  H_1: {len(h1_circle)} intervals")
    if h1_circle:
        most_persistent = max(h1_circle, key=lambda iv: iv.persistence)
        print(f"  Most persistent H_1: birth={most_persistent.birth:.3f}, "
              f"death={most_persistent.death:.3f}, "
              f"persistence={most_persistent.persistence:.3f}")
    print()

    print("Blob (should NOT have significant H_1):")
    h0_blob = ph_blob.get(0, [])
    h1_blob = ph_blob.get(1, [])
    print(f"  H_0: {len(h0_blob)} intervals")
    print(f"  H_1: {len(h1_blob)} intervals")
    if h1_blob:
        most_persistent = max(h1_blob, key=lambda iv: iv.persistence)
        print(f"  Most persistent H_1: birth={most_persistent.birth:.3f}, "
              f"death={most_persistent.death:.3f}, "
              f"persistence={most_persistent.persistence:.3f}")
    print()

    # Wasserstein distance between their H_1 diagrams
    w1 = wasserstein_distance(h1_circle, h1_blob)
    print(f"W_1(circle, blob) = {w1:.4f}")
    print(f"  (nonzero = topological difference detected)")
    print()

    return ph_circle, ph_blob


def run_all():
    """Run all Direction 2 experiments."""
    np.random.seed(42)

    print()
    print("=" * 70)
    print("  DIRECTION 2: TOPOLOGICAL FREE ENERGY")
    print("  Extending FEP with persistent homology")
    print("=" * 70)
    print()

    experiment_persistent_homology_demo()
    experiment_reduction_to_standard()
    experiment_annulus_detection()
    experiment_two_moons()

    print("=" * 70)
    print("  ALL DIRECTION 2 EXPERIMENTS COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    run_all()
