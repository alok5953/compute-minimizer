"""
Direction 5: Dynamical Inference Engines

Core idea: Instead of iterative message-passing or variational optimization,
we construct a continuous dynamical system (ODE) whose fixed points ARE the
posterior marginals of a graphical model. Running the dynamics = doing inference.

The ODE:  dx/dt = -∇_x F(x)

where F is the variational free energy:
  F[q] = E_q[log q(z) - log p(x,z)]
       = KL(q || p(z|x)) - log p(x)

For a factorized q(z) = ∏_i q_i(z_i), the mean-field free energy decomposes
into local terms, and the gradient yields coupled ODEs — one per variable.

This module implements:
1. Graphical model specification (Ising models, Gaussian MRFs)
2. The mean-field inference ODE
3. ODE integration via scipy
4. Comparison with coordinate-ascent variational inference (CAVI)
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit  # sigmoid
from dataclasses import dataclass
from typing import Optional
import time


@dataclass
class IsingModel:
    """
    Pairwise Ising model on an arbitrary graph.

    p(x) ∝ exp(∑_i h_i x_i + ∑_{i,j} J_{ij} x_i x_j)

    where x_i ∈ {-1, +1}, h_i are external fields, J_{ij} are couplings.
    """
    n: int                    # number of variables
    h: np.ndarray             # external fields (n,)
    J: np.ndarray             # coupling matrix (n, n), symmetric, zero diagonal
    neighbors: list           # neighbors[i] = list of indices j adjacent to i

    @classmethod
    def chain(cls, n: int, coupling: float = 1.0, field: float = 0.0,
              field_noise: float = 0.5) -> 'IsingModel':
        """Create a chain-structured Ising model (tree)."""
        h = np.full(n, field) + np.random.randn(n) * field_noise
        J = np.zeros((n, n))
        neighbors = [[] for _ in range(n)]
        for i in range(n - 1):
            J[i, i + 1] = coupling
            J[i + 1, i] = coupling
            neighbors[i].append(i + 1)
            neighbors[i + 1].append(i)
        return cls(n=n, h=h, J=J, neighbors=neighbors)

    @classmethod
    def grid(cls, rows: int, cols: int, coupling: float = 1.0,
             field: float = 0.0, field_noise: float = 0.5) -> 'IsingModel':
        """Create a 2D grid Ising model (loopy)."""
        n = rows * cols
        h = np.full(n, field) + np.random.randn(n) * field_noise
        J = np.zeros((n, n))
        neighbors = [[] for _ in range(n)]

        for r in range(rows):
            for c in range(cols):
                i = r * cols + c
                # right neighbor
                if c + 1 < cols:
                    j = r * cols + (c + 1)
                    J[i, j] = coupling
                    J[j, i] = coupling
                    neighbors[i].append(j)
                    neighbors[j].append(i)
                # down neighbor
                if r + 1 < rows:
                    j = (r + 1) * cols + c
                    J[i, j] = coupling
                    J[j, i] = coupling
                    neighbors[i].append(j)
                    neighbors[j].append(i)
        return cls(n=n, h=h, J=J, neighbors=neighbors)

    @classmethod
    def random_tree(cls, n: int, coupling: float = 1.0,
                    field_noise: float = 0.5) -> 'IsingModel':
        """Create a random tree-structured Ising model."""
        h = np.random.randn(n) * field_noise
        J = np.zeros((n, n))
        neighbors = [[] for _ in range(n)]

        # Build random tree via random parent selection
        for i in range(1, n):
            parent = np.random.randint(0, i)
            c = coupling * (0.5 + np.random.rand())
            J[i, parent] = c
            J[parent, i] = c
            neighbors[i].append(parent)
            neighbors[parent].append(i)

        return cls(n=n, h=h, J=J, neighbors=neighbors)


def mean_field_free_energy(m: np.ndarray, model: IsingModel) -> float:
    """
    Compute the mean-field variational free energy.

    The mean-field approximation: q(x) = ∏_i q_i(x_i) where
    q_i(x_i = +1) = (1 + m_i) / 2,  q_i(x_i = -1) = (1 - m_i) / 2

    m_i ∈ (-1, 1) is the mean magnetization of variable i.

    F[m] = -∑_i h_i m_i - ∑_{i<j} J_{ij} m_i m_j
           + ∑_i [(1+m_i)/2 log((1+m_i)/2) + (1-m_i)/2 log((1-m_i)/2)]

    The first terms are the negative expected energy.
    The last term is the negative entropy of the factorized distribution.
    """
    # Clamp to avoid log(0)
    m_safe = np.clip(m, -1 + 1e-10, 1 - 1e-10)

    # Expected energy (negative)
    energy = -np.dot(model.h, m_safe) - 0.5 * m_safe @ model.J @ m_safe

    # Negative entropy of factorized Bernoulli
    p_plus = (1 + m_safe) / 2
    p_minus = (1 - m_safe) / 2
    neg_entropy = np.sum(p_plus * np.log(p_plus) + p_minus * np.log(p_minus))

    return energy + neg_entropy


def mean_field_gradient(m: np.ndarray, model: IsingModel) -> np.ndarray:
    """
    Compute ∇_m F[m] — the gradient of the mean-field free energy.

    ∂F/∂m_i = -h_i - ∑_j J_{ij} m_j + arctanh(m_i)

    Setting this to zero gives the mean-field fixed-point equation:
        m_i = tanh(h_i + ∑_j J_{ij} m_j)
    """
    m_safe = np.clip(m, -1 + 1e-10, 1 - 1e-10)

    # Gradient components
    field_term = -model.h
    coupling_term = -model.J @ m_safe
    entropy_term = np.arctanh(m_safe)  # = 0.5 * log((1+m)/(1-m))

    return field_term + coupling_term + entropy_term


def inference_ode_rhs(t: float, m: np.ndarray, model: IsingModel,
                      damping: float = 1.0) -> np.ndarray:
    """
    Right-hand side of the inference ODE:
        dm/dt = -damping * ∇_m F[m]

    The damping factor controls the speed of dynamics.
    """
    grad = mean_field_gradient(m, model)
    dm_dt = -damping * grad

    # Project to keep m in (-1, 1): if m_i is near boundary
    # and gradient pushes it further, set derivative to 0
    for i in range(len(m)):
        if m[i] >= 1 - 1e-8 and dm_dt[i] > 0:
            dm_dt[i] = 0
        elif m[i] <= -1 + 1e-8 and dm_dt[i] < 0:
            dm_dt[i] = 0

    return dm_dt


def solve_inference_ode(model: IsingModel, m0: Optional[np.ndarray] = None,
                        t_max: float = 20.0, damping: float = 1.0,
                        rtol: float = 1e-8, atol: float = 1e-8
                        ) -> dict:
    """
    Solve the inference ODE to find posterior marginals.

    Returns dict with:
        - 'marginals': final marginal means m_i
        - 'trajectory': full trajectory m(t)
        - 'times': time points
        - 'free_energy': F[m] over time
        - 'converged': whether the ODE converged to a fixed point
        - 'wall_time': computation time in seconds
    """
    if m0 is None:
        m0 = np.random.randn(model.n) * 0.1
        m0 = np.clip(m0, -0.9, 0.9)

    start_time = time.perf_counter()

    # Solve with adaptive step size
    sol = solve_ivp(
        fun=lambda t, m: inference_ode_rhs(t, m, model, damping),
        t_span=(0, t_max),
        y0=m0,
        method='RK45',
        rtol=rtol,
        atol=atol,
        dense_output=True,
        max_step=0.5,
    )

    wall_time = time.perf_counter() - start_time

    # Compute free energy along trajectory
    free_energies = []
    for i in range(len(sol.t)):
        m_t = sol.y[:, i]
        fe = mean_field_free_energy(m_t, model)
        free_energies.append(fe)

    # Check convergence: gradient should be near zero
    m_final = sol.y[:, -1]
    grad_final = mean_field_gradient(m_final, model)
    converged = np.linalg.norm(grad_final) < 1e-5

    return {
        'marginals': m_final,
        'trajectory': sol.y,
        'times': sol.t,
        'free_energy': np.array(free_energies),
        'converged': converged,
        'wall_time': wall_time,
        'n_steps': len(sol.t),
        'final_grad_norm': np.linalg.norm(grad_final),
    }


def cavi(model: IsingModel, m0: Optional[np.ndarray] = None,
         max_iter: int = 1000, tol: float = 1e-8) -> dict:
    """
    Coordinate Ascent Variational Inference (CAVI) for mean-field Ising.

    Standard iterative algorithm: sequentially update each m_i to minimize F.

    The update rule:  m_i ← tanh(h_i + ∑_j J_{ij} m_j)

    This is the standard baseline for comparison.
    """
    if m0 is None:
        m0 = np.random.randn(model.n) * 0.1
        m0 = np.clip(m0, -0.9, 0.9)

    m = m0.copy()
    start_time = time.perf_counter()

    free_energies = [mean_field_free_energy(m, model)]
    trajectory = [m.copy()]

    for iteration in range(max_iter):
        m_old = m.copy()

        # Sequential update of all variables
        for i in range(model.n):
            local_field = model.h[i] + np.dot(model.J[i], m)
            m[i] = np.tanh(local_field)

        fe = mean_field_free_energy(m, model)
        free_energies.append(fe)
        trajectory.append(m.copy())

        # Check convergence
        if np.max(np.abs(m - m_old)) < tol:
            wall_time = time.perf_counter() - start_time
            return {
                'marginals': m,
                'trajectory': np.array(trajectory).T,
                'free_energy': np.array(free_energies),
                'converged': True,
                'wall_time': wall_time,
                'n_iterations': iteration + 1,
            }

    wall_time = time.perf_counter() - start_time
    return {
        'marginals': m,
        'trajectory': np.array(trajectory).T,
        'free_energy': np.array(free_energies),
        'converged': False,
        'wall_time': wall_time,
        'n_iterations': max_iter,
    }


def belief_propagation(model: IsingModel, max_iter: int = 200,
                       damping: float = 0.5, tol: float = 1e-8) -> dict:
    """
    Loopy Belief Propagation for Ising model.

    On trees, BP computes exact marginals. On loopy graphs, it's approximate
    but often better than mean-field.

    Messages: mu_{i->j}(x_j) proportional to sum over x_i of psi * product of incoming

    For binary Ising, we parameterize messages by a single scalar:
    μ_{i→j} = log-ratio of message for +1 vs -1.
    """
    start_time = time.perf_counter()

    # Initialize messages: μ_{i→j} for each directed edge
    messages = {}
    for i in range(model.n):
        for j in model.neighbors[i]:
            messages[(i, j)] = 0.0  # log-ratio, initially neutral

    for iteration in range(max_iter):
        max_change = 0.0

        for i in range(model.n):
            for j in model.neighbors[i]:
                # Compute new message from i to j
                # In log-ratio form for Ising:
                # μ_{i→j} = atanh(tanh(J_{ij}) * tanh(h_i + ∑_{k∈N(i)\j} μ_{k→i}))

                incoming = model.h[i]
                for k in model.neighbors[i]:
                    if k != j:
                        incoming += messages[(k, i)]

                new_msg = np.arctanh(
                    np.clip(np.tanh(model.J[i, j]) * np.tanh(incoming),
                            -1 + 1e-10, 1 - 1e-10)
                )

                # Damped update
                old_msg = messages[(i, j)]
                messages[(i, j)] = damping * old_msg + (1 - damping) * new_msg
                max_change = max(max_change, abs(messages[(i, j)] - old_msg))

        if max_change < tol:
            break

    # Compute marginals from converged messages
    marginals = np.zeros(model.n)
    for i in range(model.n):
        belief = model.h[i]
        for k in model.neighbors[i]:
            belief += messages[(k, i)]
        marginals[i] = np.tanh(belief)

    wall_time = time.perf_counter() - start_time

    return {
        'marginals': marginals,
        'converged': iteration < max_iter - 1,
        'wall_time': wall_time,
        'n_iterations': iteration + 1,
    }


def exact_marginals_tree(model: IsingModel) -> np.ndarray:
    """
    Compute exact marginals for a tree-structured Ising model
    using the junction tree algorithm (which reduces to BP on trees).

    On trees, BP converges in exactly 2 passes (leaves→root, root→leaves).
    """
    result = belief_propagation(model, max_iter=model.n * 2, damping=0.0)
    return result['marginals']


def exact_marginals_bruteforce(model: IsingModel) -> np.ndarray:
    """
    Compute exact marginals by brute-force enumeration.
    Only feasible for n ≤ 20.
    """
    assert model.n <= 20, f"Brute force only for n≤20, got {model.n}"

    n = model.n
    marginals = np.zeros(n)
    log_Z = -np.inf  # log partition function

    for config_int in range(2**n):
        # Convert integer to spin configuration
        x = np.array([(config_int >> i) & 1 for i in range(n)]) * 2 - 1  # {-1, +1}

        # Compute log-probability (unnormalized)
        log_p = np.dot(model.h, x) + 0.5 * x @ model.J @ x

        # Accumulate into partition function
        if log_Z == -np.inf:
            log_Z = log_p
        else:
            log_Z = np.logaddexp(log_Z, log_p)

    # Compute marginals
    for config_int in range(2**n):
        x = np.array([(config_int >> i) & 1 for i in range(n)]) * 2 - 1
        log_p = np.dot(model.h, x) + 0.5 * x @ model.J @ x
        prob = np.exp(log_p - log_Z)
        marginals += prob * x

    return marginals
