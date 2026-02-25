# Beyond Gradient Descent

**A Mathematical Foundation for Intelligence Without Scale**

Five mathematical directions toward structured AI that operates without large-scale training, massive datasets, or gradient descent. Pure Python (~8,200 lines, numpy + scipy only).

---

## The Thesis

Current deep learning is a brute-force numerical approximation to a problem that admits structurally efficient mathematical solutions. On structured problems, the right mathematics beats scale:

| Capability | Neural/Gradient | This Framework |
|---|---|---|
| Program discovery | Approximate (MSE > 0) | **Exact** (symbolic) |
| Topology awareness | Blind | **Persistent homology** |
| Inconsistency detection | Local only | **Global** (sheaf cohomology) |
| Inference | Needs training | **Training-free** (ODE/CAVI) |
| Compositionality | Approximate | **Provably exact** (functorial) |

## Quick Start

```python
from bgd import auto_analyze
import numpy as np

# Just provide data — structure is discovered automatically
theta = np.linspace(0, 2*np.pi, 30, endpoint=False)
ring = np.column_stack([np.cos(theta), np.sin(theta)])

result = auto_analyze(data=ring, name="my data")
print(result.summary())
# -> Topology: b1 = 1 (one loop detected)
# -> Symmetry: cyclic (auto-detected)
# -> Inference: converged in 0.001s
```

### Full Analysis (All 5 Directions)

```python
from bgd import StructuredProblem, StructuredReasoner

problem = StructuredProblem(
    name="sensor network",
    data=positions,                              # -> topology (Dir 2)
    knowledge={                                  # -> sheaf cohomology (Dir 4)
        "north": {"signal": True, "noise": False},
        "south": {"signal": False, "noise": False},
    },
    examples=[{"x": 1, "y": 0}, {"x": 0, "y": 1}],  # -> synthesis (Dir 3)
    target_fn=lambda e: e["x"]**2 + e["y"]**2,
    variables=["x", "y"],
    symmetry="cyclic_30",                        # -> categorical K_C (Dir 1)
    graph_spec="chain_30",                       # -> inference (Dir 5)
)

result = StructuredReasoner().analyze(problem)
print(result.summary())
print(result.to_dict())  # JSON-serializable
```

### Fully Automatic (Zero Configuration)

```python
from bgd import auto_analyze

result = auto_analyze(
    data=my_points,          # topology + symmetry + graph auto-detected
    knowledge=my_knowledge,  # context overlaps auto-inferred
    examples=my_examples,    # variables auto-detected
    target_fn=my_function,
)
```

## Five Directions

### 1. Categorical Compression (K_C)
Kolmogorov complexity for morphisms in categories. Measures the complexity of *relationships*, not just data.
- Subadditivity: K_C(g.f) <= K_C(f) + K_C(g) — **proven**
- For Z/nZ: K_C(g^k) = min(k, n-k) — matches theory

### 2. Topological Free Energy (F_top)
Persistent homology + free energy principle. Detects topological features invisible to KL divergence.
- Circle vs blob: H_1 persistence 1.394 vs 0.111 (**12.6x**)
- Annulus matching: ring 42% better than blob

### 3. Algebraic Program Synthesis
Quotient algebras for exponentially faster program search.
- **19.9x** speedup at size 8, **32.8x** at size 9
- Synthesizes exact symbolic programs from 7 examples
- Extends to list operations (map, filter, fold, reverse)

### 4. Sheaf-Theoretic Reasoning
Knowledge bases as presheaves, inconsistencies via Cech cohomology.
- Detects non-local contradictions **invisible** to Prolog-style resolution
- Identifies structural origin of inconsistencies

### 5. Dynamical Inference
ODEs whose fixed points are posterior marginals. Zero training data required.
- ODE, CAVI, and BP converge to same fixed point (< 1e-8 error)
- Scales to n=1000+ variables in under a second
- Free energy monotonically decreasing — **100%** verified

## Key Results

| Metric | Value |
|---|---|
| Algebraic search speedup (size 9) | **32.8x** |
| PH discrimination (circle vs blob) | **12.6x** |
| Non-local inconsistency detection | Cohomology **detects**, resolution **misses** |
| Inference (n=1000) | CAVI 0.14s, ODE 0.33s, **zero training** |
| Convergence hypothesis | **17.2x** ratio, 5/5 components higher |
| Full demo (30 sensors -> exact formula) | **< 1 second** |
| Dependencies | numpy + scipy (**no ML frameworks**) |

## Project Structure

```
bgd/                         # Unified reasoning engine
  __init__.py                 #   StructuredProblem, StructuredReasoner, auto_analyze
  problem.py                  #   Problem specification
  engine.py                   #   Auto-detection + orchestration
  analysis.py                 #   Rich result objects (.summary(), .to_dict())
  auto.py                     #   Automatic structure discovery
  _adapters.py                #   Bridge to direction implementations

src/                          # Direction implementations
  direction1_categorical/     #   Categorical K_C
  direction2_topological/     #   Persistent homology + topological FEP
  direction3_synthesis/       #   Algebraic program synthesis (arithmetic + lists)
  direction4_sheaf/           #   Sheaf cohomology
  direction5_dynamical/       #   ODE/CAVI/BP inference
  integration/                #   Cross-direction bridges
  experiments/                #   Benchmarks + demos

demos/                        # Advanced demos
  sensor_fusion.py            #   Figure-eight sensor network (all 5 dirs)
  auto_discovery.py           #   Automatic structure discovery (3 scenarios)

tests/                        # Test suite (26 tests)
  test_engine.py

paper.md                      # Research paper
RESULTS.md                    # Comprehensive experimental results
full-document.md              # 225KB research document (8 frameworks, 7 gaps, 6 directions)
```

## Running

```bash
# Run demos
python -m demos.sensor_fusion
python -m demos.auto_discovery

# Run full experiment suite (~25s)
python -m src.experiments.run_all

# Run neural baselines benchmark
python -m src.experiments.neural_baselines

# Run tests
python -m tests.test_engine
```

## Requirements

- Python >= 3.10
- numpy >= 1.24
- scipy >= 1.10

No ML frameworks. No GPU. No training data.
