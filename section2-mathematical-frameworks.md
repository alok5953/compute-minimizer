# Section 2: Mathematical Frameworks for Intelligence

This section develops eight mathematical frameworks, each offering a fundamentally different foundation for intelligence than the gradient-descent-on-transformers paradigm. For each framework, we provide formal definitions, key theorems, specific open problems relevant to AI, and connections to the limitations identified in Section 1.

---

## 2.1 Algorithmic Information Theory and Compression

### Core Definitions

**Definition 2.1.1 (Kolmogorov Complexity).** Let $U$ be a fixed universal Turing machine. The *Kolmogorov complexity* of a string $x \in \{0,1\}^*$ is:

$$K_U(x) = \min\{|p| : U(p) = x\}$$

where $|p|$ denotes the length of program $p$ in bits. By the invariance theorem (Li and Vitanyi, 2019, Theorem 2.1.1), for any two universal Turing machines $U_1, U_2$:

$$|K_{U_1}(x) - K_{U_2}(x)| \leq c$$

where $c$ depends only on $U_1$ and $U_2$, not on $x$. We therefore write $K(x)$ without specifying the machine.

**Definition 2.1.2 (Conditional Kolmogorov Complexity).** The complexity of $x$ given $y$ is:

$$K(x|y) = \min\{|p| : U(p, y) = x\}$$

This captures how much *additional* information $x$ contains beyond what is already in $y$.

**Definition 2.1.3 (Solomonoff's Universal Prior).** The *universal a priori probability* of string $x$ is:

$$M(x) = \sum_{p : U(p) = x^*} 2^{-|p|}$$

where the sum ranges over all programs $p$ that produce output beginning with $x$ (the notation $x^*$ denotes that $x$ is a prefix of the output). This is a semimeasure on $\{0,1\}^*$ — it sums to at most 1.

**Definition 2.1.4 (Minimum Description Length).** Given a model class $\mathcal{M}$ and data $D$, the MDL-optimal model is:

$$M^* = \arg\min_{M \in \mathcal{M}} \left[ L(M) + L(D | M) \right]$$

where $L(M)$ is the description length of the model and $L(D|M)$ is the description length of the data given the model (Grunwald, 2007).

### Key Theorems

**Theorem 2.1.1 (Solomonoff Completeness, Solomonoff 1964).** The universal prior $M$ dominates every computable measure $\mu$: there exists a constant $c_\mu$ (depending only on $\mu$) such that for all strings $x$:

$$M(x) \geq c_\mu \cdot \mu(x)$$

This means $M$ assigns at least as much probability (up to a constant) as any computable predictor. In the prediction setting, Solomonoff's predictor converges to the true distribution at a rate of $O(K(\mu)/n)$ where $n$ is the sequence length.

**Theorem 2.1.2 (Levin's Universal Search, Levin 1973).** For any search problem where the solution can be verified in time $t(n)$, Levin's universal search algorithm finds the solution in time:

$$O\left(\sum_p 2^{|p|} \cdot t_p\right)$$

where the sum is over all programs, and $t_p$ is the running time of program $p$. For the correct program $p^*$, this gives $O(2^{K(p^*)} \cdot t_{p^*})$ — *optimal up to a multiplicative constant in the exponent*.

**Theorem 2.1.3 (Incomputability of $K$).** Kolmogorov complexity is not computable: there is no Turing machine that, given input $x$, outputs $K(x)$. Moreover, $K$ is not even *approximable from above* — there is no computable function $f$ such that $f(x) \geq K(x)$ for all $x$ with $\lim_{|x| \to \infty} f(x) - K(x) = 0$.

### The Intelligence-as-Compression Thesis

Hutter (2005) formalizes the connection between compression and intelligence through the AIXI agent:

$$a_k^* = \arg\max_{a_k} \sum_{o_k r_k} \ldots \max_{a_m} \sum_{o_m r_m} (r_k + \ldots + r_m) \sum_{q : U(q, a_1 \ldots a_k) = o_1 r_1 \ldots o_k r_k} 2^{-|q|}$$

AIXI chooses actions to maximize expected future reward, where the expectation is taken with respect to the universal prior over environments. It is provably optimal — no other agent achieves higher expected reward in the class of all computable environments. But it is incomputable.

**The gap with current AI.** Neural networks are *specific* compressors: they compress data into parameter values via gradient descent. The description length they achieve is bounded below by:

$$L_{\text{NN}}(D) \geq K(D) + K(\mathcal{A}) + \Delta(\mathcal{A}, D)$$

where $K(\mathcal{A})$ is the complexity of the architecture and $\Delta(\mathcal{A}, D) \geq 0$ is the *structural mismatch* — the additional cost of expressing the data's structure in a format the architecture cannot natively represent. For transformers, $\Delta$ is zero for sequential patterns but can be large for hierarchical, algebraic, or topological patterns.

### Open Problems for AI

**Problem 2.1.A.** *Tractable Solomonoff approximation.* Can we design a prediction scheme that:
(a) converges to the true distribution faster than neural networks on structured data;
(b) has polynomial time complexity per prediction;
(c) provably approaches Solomonoff's prior as compute increases?

**Problem 2.1.B.** *Adaptive architecture selection via MDL.* Given data $D$, can we efficiently compute (or approximate) the MDL-optimal *architecture* — not just the MDL-optimal parameters within a fixed architecture?

**Key References:** Li and Vitanyi (2019), Hutter (2005), Solomonoff (1964), Levin (1973), Grunwald (2007), Chaitin (1987), Schmidhuber (2004).

---

## 2.2 Category Theory and Compositional Intelligence

### Core Definitions

**Definition 2.2.1 (Category).** A *category* $\mathcal{C}$ consists of:
- A collection $\text{Ob}(\mathcal{C})$ of *objects*
- For each pair $A, B \in \text{Ob}(\mathcal{C})$, a set $\text{Hom}_\mathcal{C}(A, B)$ of *morphisms*
- An identity morphism $\text{id}_A$ for each object $A$
- A composition $\circ : \text{Hom}(B, C) \times \text{Hom}(A, B) \to \text{Hom}(A, C)$

satisfying associativity and identity laws.

**Definition 2.2.2 (Functor).** A *functor* $F: \mathcal{C} \to \mathcal{D}$ is a structure-preserving map: it sends objects to objects and morphisms to morphisms, preserving identity ($F(\text{id}_A) = \text{id}_{F(A)}$) and composition ($F(g \circ f) = F(g) \circ F(f)$).

**Definition 2.2.3 (Natural Transformation).** Given functors $F, G: \mathcal{C} \to \mathcal{D}$, a *natural transformation* $\eta: F \Rightarrow G$ is a family of morphisms $\{\eta_A : F(A) \to G(A)\}_{A \in \text{Ob}(\mathcal{C})}$ satisfying the naturality condition: for every $f: A \to B$, we have $\eta_B \circ F(f) = G(f) \circ \eta_A$.

**Definition 2.2.4 (Monoidal Category).** A *monoidal category* $(\mathcal{C}, \otimes, I)$ is a category $\mathcal{C}$ equipped with:
- A bifunctor $\otimes : \mathcal{C} \times \mathcal{C} \to \mathcal{C}$ (the *tensor product*)
- A unit object $I$
- Natural isomorphisms for associativity $\alpha: (A \otimes B) \otimes C \cong A \otimes (B \otimes C)$ and unit laws

satisfying coherence conditions (Mac Lane, 1998, Chapter VII).

**Definition 2.2.5 (Kan Extension).** Given functors $K: \mathcal{A} \to \mathcal{B}$ and $F: \mathcal{A} \to \mathcal{C}$, the *left Kan extension* of $F$ along $K$ is a functor $\text{Lan}_K F: \mathcal{B} \to \mathcal{C}$ equipped with a natural transformation $\eta: F \Rightarrow (\text{Lan}_K F) \circ K$ that is universal: for any functor $G: \mathcal{B} \to \mathcal{C}$ with a natural transformation $\alpha: F \Rightarrow G \circ K$, there exists a unique $\beta: \text{Lan}_K F \Rightarrow G$ with $\alpha = (\beta \circ K) \cdot \eta$.

Mac Lane's famous dictum: "All concepts are Kan extensions" (Mac Lane, 1998, p. 248).

### Why Functors Model Representation

A *representation* in AI is a mapping from the domain of discourse to a computational space. Formally:

$$R: \mathcal{D}_{\text{world}} \to \mathcal{D}_{\text{compute}}$$

If we model both domains as categories (objects are entities, morphisms are relationships), then a *good* representation should be a *functor*: it should preserve the compositional structure of the world. Specifically:

- If $A \xrightarrow{f} B$ is a relationship in the world, then $R(A) \xrightarrow{R(f)} R(B)$ should be the corresponding computational relationship.
- If two relationships compose in the world ($g \circ f$), they should compose in the representation ($R(g) \circ R(f) = R(g \circ f)$).

Neural embeddings violate this. The embedding of a composed concept is *not* the composition of the embeddings — it is an *approximation* learned from data. The gap between $R(g \circ f)$ and $R(g) \circ R(f)$ is the *compositionality error*, which accumulates over long reasoning chains (as argued in Section 1.5).

### The DisCoCat Framework

Coecke, Sadrzadeh, and Clark (2010) formalize compositional distributional semantics using *compact closed categories*. In this framework:

- Nouns are objects in a category
- Sentences are morphisms
- The meaning of a sentence is computed by *composing* the meanings of its parts using the tensor product and the compact closed structure

The meaning of "John loves Mary" is:

$$\overrightarrow{\text{John}} \otimes \overline{\text{loves}} \otimes \overrightarrow{\text{Mary}}$$

where $\overrightarrow{\text{John}}$ and $\overrightarrow{\text{Mary}}$ are vectors (objects in $\textbf{FdVect}$, the category of finite-dimensional vector spaces) and $\overline{\text{loves}}$ is a tensor (a morphism) that "contracts" with the noun vectors to produce a sentence meaning.

This achieves exact compositionality by construction — the meaning of the whole is a *function* of the meanings of the parts, with no approximation error.

### Operads for Multi-Input Composition

**Definition 2.2.6 (Operad).** An *operad* $\mathcal{O}$ consists of:
- A set $\mathcal{O}(n)$ for each $n \geq 0$ (the $n$-ary operations)
- Composition maps $\gamma: \mathcal{O}(k) \times \mathcal{O}(j_1) \times \ldots \times \mathcal{O}(j_k) \to \mathcal{O}(j_1 + \ldots + j_k)$
- An identity element $\text{id} \in \mathcal{O}(1)$

satisfying associativity and unit laws.

Operads generalize categories to handle operations with multiple inputs. This is essential for modeling how multiple premises combine to yield a conclusion — binary composition (as in categories) is insufficient for logical reasoning, which often has $n$-ary rules.

### Open Problems for AI

**Problem 2.2.A.** *Functorial learning.* Given paired examples $(x_i, y_i)$ where $x_i$ is in domain $\mathcal{C}$ and $y_i$ is in domain $\mathcal{D}$ (both categories), learn a functor $F: \mathcal{C} \to \mathcal{D}$ that is consistent with the examples and extends to new objects/morphisms.

**Problem 2.2.B.** *Categorical generalization.* Prove that a functor learned from a finite subcategory extends uniquely (or near-uniquely) to the full category under appropriate conditions (analogous to analytic continuation in complex analysis).

**Key References:** Mac Lane (1998), Fong and Spivak (2019), Coecke et al. (2010), Baez and Stay (2010), Spivak (2014), Riehl (2016), Leinster (2014).

---

## 2.3 Topology and Geometry of Computation

### Persistent Homology and TDA

**Definition 2.3.1 (Simplicial Complex).** A *simplicial complex* $K$ on a vertex set $V$ is a collection of subsets of $V$ (called *simplices*) that is closed under taking subsets: if $\sigma \in K$ and $\tau \subseteq \sigma$, then $\tau \in K$.

**Definition 2.3.2 (Persistent Homology).** Given a filtered simplicial complex $K_0 \subseteq K_1 \subseteq \ldots \subseteq K_n$ (obtained, e.g., from Vietoris-Rips complexes at increasing radius), the $k$-th persistent homology tracks the birth and death of $k$-dimensional topological features across the filtration.

The output is a *persistence diagram*: a multiset of points $(b_i, d_i) \in \mathbb{R}^2$ where $b_i$ is the birth time and $d_i$ is the death time of the $i$-th feature. Long-lived features (far from the diagonal $b = d$) represent robust topological structure; short-lived features represent noise.

**Theorem 2.3.1 (Stability of Persistent Homology, Cohen-Steiner, Edelsbrunner, and Harer, 2007).** The bottleneck distance between persistence diagrams is Lipschitz with respect to the $L^\infty$ distance between the underlying filtration functions:

$$d_B(\text{PD}(f), \text{PD}(g)) \leq \|f - g\|_\infty$$

This stability result is crucial: it means persistent homology is *robust* to perturbations, unlike point-based statistics.

### Information Geometry

**Definition 2.3.3 (Statistical Manifold).** A *statistical manifold* is a family of probability distributions $\{p_\theta : \theta \in \Theta\}$ parameterized by $\theta \in \Theta \subset \mathbb{R}^d$, viewed as a Riemannian manifold with the *Fisher information metric*:

$$g_{ij}(\theta) = \mathbb{E}_{p_\theta}\left[\frac{\partial \log p_\theta(x)}{\partial \theta_i} \cdot \frac{\partial \log p_\theta(x)}{\partial \theta_j}\right]$$

**Theorem 2.3.2 (Amari, 2016).** The natural gradient $\tilde{\nabla}_\theta \mathcal{L} = G(\theta)^{-1} \nabla_\theta \mathcal{L}$, where $G(\theta)$ is the Fisher information matrix, is the steepest descent direction in the *distribution space* (as opposed to parameter space). Standard gradient descent conflates the geometry of the parameter space with the geometry of the distribution space — these are different.

**Implication for AI:** Gradient descent on neural network parameters follows the wrong geometry. The natural gradient follows the correct geometry but is expensive to compute ($G$ is $d \times d$ for $d$ parameters). This is a fundamental tension in the current paradigm: the computationally cheap algorithm (SGD) uses the wrong metric, and the geometrically correct algorithm (natural gradient) is too expensive. A framework that works directly in distribution space would avoid this tension entirely.

### Algebraic Topology of Neural Networks

**Theorem 2.3.3 (Naitzat, Zhitnikov, and Lim, 2020).** As data passes through the layers of a ReLU neural network, the topology of the data manifold simplifies: Betti numbers $\beta_k$ decrease monotonically (with each layer). The network progressively "flattens" the data's topological features.

**Interpretation.** Neural networks work by *topological simplification* — they collapse the rich topological structure of the input into a topologically simple representation (ideally, a set of disconnected components, one per class). This is effective for classification but *destroys topological information* that may be relevant for understanding.

### Sheaf Theory for Local-to-Global Reasoning

**Definition 2.3.4 (Presheaf).** A *presheaf* $\mathcal{F}$ on a topological space $X$ is a functor $\mathcal{F}: \text{Open}(X)^{\text{op}} \to \textbf{Set}$ assigning to each open set $U$ a set $\mathcal{F}(U)$ (the "sections over $U$") and to each inclusion $U \subseteq V$ a "restriction map" $\rho_{V,U}: \mathcal{F}(V) \to \mathcal{F}(U)$.

**Definition 2.3.5 (Sheaf).** A presheaf $\mathcal{F}$ is a *sheaf* if it satisfies:
1. **Locality:** If two sections agree on every open set in a cover, they are equal.
2. **Gluing:** If sections on overlapping open sets agree on the overlaps, they can be glued into a global section.

Sheaves formalize *local-to-global reasoning*: they describe how local information combines into global information, subject to consistency constraints. This is a natural model for knowledge: local facts (valid in specific contexts) combine into global understanding (valid across all contexts), but only when they are consistent.

### Hyperbolic Geometry for Hierarchical Data

Nickel and Kiela (2017) demonstrate that hyperbolic spaces (constant negative curvature) embed hierarchical structures exponentially more efficiently than Euclidean spaces. In the Poincare disk model:

$$d_{\mathbb{H}}(x, y) = \text{arccosh}\left(1 + 2\frac{\|x - y\|^2}{(1 - \|x\|^2)(1 - \|y\|^2)}\right)$$

A tree with branching factor $b$ and depth $d$ has $b^d$ leaves. In Euclidean space, embedding these leaves with unit separation requires $\Omega(b^d)$ dimensions. In hyperbolic space, it requires only $O(d)$ dimensions — an *exponential* savings.

### Open Problems for AI

**Problem 2.3.A.** *Topological invariants for reasoning.* Can we define topological invariants of a reasoning problem (analogous to Betti numbers) that predict the difficulty of the problem and the resources needed to solve it?

**Problem 2.3.B.** *Sheaf-valued intelligence.* Can we build a reasoning system where knowledge is represented as a sheaf and inference is computed via sheaf cohomology?

**Key References:** Edelsbrunner and Harer (2010), Amari (2016), Ghrist (2014), Bronstein et al. (2021), Naitzat et al. (2020), Nickel and Kiela (2017), Curry (2014).

---

## 2.4 Logic, Type Theory, and Formal Reasoning

### The Curry-Howard-Lambek Correspondence

The deepest structural result connecting logic, computation, and category theory:

| Logic | Type Theory / Programming | Category Theory |
|-------|---------------------------|-----------------|
| Proposition | Type | Object |
| Proof | Program / Term | Morphism |
| Implication $A \Rightarrow B$ | Function type $A \to B$ | Exponential object $B^A$ |
| Conjunction $A \wedge B$ | Product type $A \times B$ | Product $A \times B$ |
| Disjunction $A \vee B$ | Sum type $A + B$ | Coproduct $A + B$ |
| True | Unit type $\mathbb{1}$ | Terminal object $1$ |
| False | Empty type $\mathbb{0}$ | Initial object $0$ |

**Theorem 2.4.1 (Curry-Howard-Lambek).** There is an equivalence between:
- Proofs in intuitionistic propositional logic
- Simply typed lambda calculus terms
- Morphisms in cartesian closed categories

This means that *proving a theorem*, *writing a correct program*, and *constructing a morphism in a category* are the *same mathematical operation* seen from three perspectives.

### Homotopy Type Theory

HoTT (The Univalent Foundations Program, 2013) extends the Curry-Howard correspondence by adding a topological dimension:

| Traditional | HoTT |
|---|---|
| Type $A$ | Space |
| Term $a : A$ | Point in the space |
| Identity type $a =_A b$ | Path from $a$ to $b$ |
| Higher identity $p =_{a=b} q$ | Homotopy between paths |
| Type equivalence | Homotopy equivalence |

**The Univalence Axiom.** $(A \simeq B) \simeq (A =_{\mathcal{U}} B)$: equivalent types are *equal* types (as elements of a universe $\mathcal{U}$). This collapses the distinction between "isomorphic" and "equal" — two things that have the same structure *are* the same thing.

### Dependent Types

**Definition 2.4.1 (Dependent Function Type).** Given a type $A$ and a family of types $B: A \to \mathcal{U}$, the dependent function type is:

$$\Pi(x : A). B(x)$$

A term of this type is a function that, given $a : A$, produces a term of type $B(a)$. This can express arbitrary propositions as types:

- "For all $n : \mathbb{N}$, $n + 0 = n$" becomes a term of type $\Pi(n : \mathbb{N}). (n + 0 =_\mathbb{N} n)$
- A proof of this proposition is a *function* that, given any natural number $n$, produces evidence that $n + 0 = n$.

### Gödel's Incompleteness and Its Implications

**Theorem 2.4.2 (Gödel's First Incompleteness Theorem, 1931).** Any consistent formal system $F$ capable of expressing basic arithmetic contains statements that are true but unprovable in $F$.

**Theorem 2.4.3 (Gödel's Second Incompleteness Theorem).** No consistent formal system $F$ capable of expressing basic arithmetic can prove its own consistency.

**Implications for AI:**

1. **No single formal system suffices.** Any AI system based on a fixed formal system will encounter true statements it cannot prove. To overcome this, the system must be able to *extend* its formal system — add new axioms, new rules, new types.

2. **Self-referential reasoning is limited.** A system cannot fully reason about its own reasoning. This limits the power of any fixed meta-reasoning architecture.

3. **The escape hatch: hierarchies of systems.** By Gödel numbering, a system $F_1$ can encode and reason about another system $F_0$. A hierarchy $F_0 \subset F_1 \subset F_2 \subset \ldots$ can transcend individual limitations, though the hierarchy itself is limited by transfinite issues.

### Linear Logic and Resource-Aware Computation

**Definition 2.4.2 (Linear Logic, Girard 1987).** Linear logic modifies classical logic by making the *structural rules* (weakening and contraction) explicit:

- **No implicit weakening:** A premise $A$ cannot be silently discarded — it must be explicitly consumed or cancelled.
- **No implicit contraction:** A premise $A$ cannot be silently duplicated — it is used exactly once.

The exponential modalities $!A$ ("of course $A$") and $?A$ ("why not $A$") reintroduce weakening and contraction in a controlled way.

**Relevance to AI:** Linear logic models *resource-bounded reasoning*. In a world with limited cognitive resources (time, memory, attention), each piece of evidence should be used deliberately, not freely duplicated or discarded. This could formalize the concept of "bounded rationality" (Simon, 1955) in a mathematically rigorous way.

### Open Problems for AI

**Problem 2.4.A.** *Type-theoretic AI.* Can we build an AI system that reasons by constructing terms of dependent types? The system would: (1) represent knowledge as types; (2) answer questions by finding inhabitants of query types; (3) guarantee correctness by type checking.

**Problem 2.4.B.** *Gödelian meta-reasoning.* Can we design a system that uses Gödel numbering to reason about its own formal system and decide when to extend it with new axioms?

**Key References:** The Univalent Foundations Program (2013), Girard et al. (1989), Sorensen and Urzyczyn (2006), Martin-Löf (1984), Gödel (1931), Girard (1987).

---

## 2.5 Free Energy Principle and Active Inference

### Variational Free Energy

**Definition 2.5.1 (Variational Free Energy).** Given a generative model $p(x, z)$ with observations $x$ and latent variables $z$, and an approximate posterior $q(z)$, the *variational free energy* is:

$$F[q] = \mathbb{E}_{q(z)}[\log q(z) - \log p(x, z)]$$

This decomposes as:

$$F[q] = D_{\text{KL}}(q(z) \| p(z|x)) - \log p(x)$$

Since $D_{\text{KL}} \geq 0$, free energy is an *upper bound* on surprise: $F \geq -\log p(x)$. Minimizing $F$ with respect to $q$ makes $q$ approximate the true posterior; minimizing $F$ with respect to actions changes the world to match predictions.

**Definition 2.5.2 (Markov Blanket).** A *Markov blanket* of a set of variables $S$ in a Bayesian network is the minimal set $B$ such that $S$ is conditionally independent of everything else given $B$. Formally:

$$S \perp\!\!\!\perp (V \setminus S \setminus B) | B$$

The Markov blanket separates "self" from "environment" — it is the statistical boundary of a system.

### Active Inference

The key insight: an agent can minimize free energy in two ways:

1. **Perception:** Update $q(z)$ to better approximate $p(z|x)$ — change your beliefs to match the world.
2. **Action:** Change $x$ by acting on the world — change the world to match your beliefs.

$$a^* = \arg\min_a F[q, a] = \arg\min_a \mathbb{E}_{q(z)}[\log q(z) - \log p(x_a, z)]$$

where $x_a$ denotes the observations that would result from action $a$. This unifies perception and action under a single mathematical principle.

### Connection to Optimal Control

Active inference is closely related to classical optimal control:

**Hamilton-Jacobi-Bellman equation:**
$$-\frac{\partial V}{\partial t}(x, t) = \min_u \left[c(x, u) + \nabla_x V \cdot f(x, u)\right]$$

**Pontryagin's Maximum Principle:** Introduces a co-state (adjoint) variable $\lambda$ and maximizes the Hamiltonian $H(x, u, \lambda) = \lambda^T f(x, u) - c(x, u)$.

Active inference can be seen as a special case where the cost function is the (expected) free energy and the dynamics include both the world model and the agent's internal states.

### Hierarchical Predictive Processing

The brain is hypothesized to implement hierarchical active inference:

$$F = \sum_{\ell=0}^{L} F_\ell = \sum_{\ell=0}^{L} \mathbb{E}_{q_\ell}[\log q_\ell(z_\ell) - \log p(z_{\ell-1} | z_\ell)]$$

Each level $\ell$ predicts the level below. Prediction errors propagate upward; predictions propagate downward. This creates a bidirectional flow of information that simultaneously performs perception (bottom-up error signals) and imagination (top-down predictions).

### Open Problems for AI

**Problem 2.5.A.** *Non-neural active inference.* Can the FEP be implemented without using neural networks for the generative model? The current implementations (e.g., deep active inference) use deep networks, reintroducing the limitations of Section 1.

**Problem 2.5.B.** *Hierarchical Markov blankets.* Formalize the notion of a "tower of Markov blankets" — nested systems at different scales. Define the mathematical relationships between the free energies at different levels.

**Key References:** Friston (2010), Parr et al. (2022), Buckley et al. (2017), Da Costa et al. (2024).

---

## 2.6 Non-Linear Dynamics and Edge-of-Chaos Computation

### Reservoir Computing

**Definition 2.6.1 (Echo State Network).** An *echo state network* (ESN) consists of:
- An input-to-reservoir weight matrix $W_{\text{in}} \in \mathbb{R}^{N \times d_{\text{in}}}$
- A reservoir weight matrix $W \in \mathbb{R}^{N \times N}$ (fixed, random, sparse)
- A readout matrix $W_{\text{out}} \in \mathbb{R}^{d_{\text{out}} \times N}$ (trained)

The dynamics are:

$$x(t+1) = \tanh(W x(t) + W_{\text{in}} u(t))$$
$$y(t) = W_{\text{out}} x(t)$$

The key insight: only $W_{\text{out}}$ is trained (by linear regression). The reservoir dynamics $W$ are *fixed*. This separates the "dynamics" (which provide computational richness) from the "readout" (which is a simple linear map).

**Definition 2.6.2 (Echo State Property).** A reservoir has the *echo state property* if the effect of initial conditions vanishes over time: for any two initial states $x(0), x'(0)$ driven by the same input sequence:

$$\|x(t) - x'(t)\| \to 0 \quad \text{as } t \to \infty$$

A sufficient condition is that the spectral radius $\rho(W) < 1$, though this is not necessary in general.

### Computation at the Edge of Chaos

**Theorem 2.6.1 (Langton, 1990, informal).** In a parameterized family of dynamical systems (e.g., cellular automata indexed by a rule table), computational universality emerges at the *phase transition* between ordered dynamics ($\lambda_{\max} < 0$) and chaotic dynamics ($\lambda_{\max} > 0$).

More precisely, Langton's parameter $\lambda$ (the fraction of non-quiescent transitions in a cellular automaton rule) predicts the dynamical regime:
- $\lambda \approx 0$: ordered (fixed points, short cycles)
- $\lambda \approx 1$: chaotic (pseudo-random behavior)
- $\lambda = \lambda_c$: complex dynamics capable of supporting computation

This suggests that the *dynamical regime* — not the architecture — is the key determinant of computational power.

### Attractors as Solutions

A profound idea: instead of optimizing a loss function to find a solution, design a dynamical system whose *attractors* are the solutions.

For a system $\dot{x} = f(x)$, a stable attractor $x^*$ satisfies:
1. $f(x^*) = 0$ (it is a fixed point)
2. All eigenvalues of $Df(x^*)$ have negative real part (it is stable)
3. The basin of attraction includes a large region of initial conditions

If $f$ can be designed so that its attractors correspond to correct answers to a reasoning problem, then solving the problem reduces to *running the dynamics* — no optimization required.

**Example: Hopfield Networks.** The Hopfield network (1982) stores patterns as attractors of a discrete dynamical system $x_{t+1} = \text{sign}(Wx_t)$. Given a corrupted pattern as initial condition, the dynamics converge to the nearest stored pattern. This is *associative memory* implemented as attractor dynamics, with no gradient descent.

### Open Problems for AI

**Problem 2.6.A.** *Dynamical systems for logical inference.* Can we design a continuous dynamical system whose attractors correspond to the satisfying assignments of a Boolean formula? If so, the dynamics would solve SAT without search.

**Problem 2.6.B.** *Lyapunov spectrum and formal languages.* For a reservoir computer, characterize the relationship between the Lyapunov spectrum of the reservoir dynamics and the class of formal languages it can recognize.

**Key References:** Strogatz (2015), Jaeger (2001), Langton (1990), Lukosevicius and Jaeger (2009), Wolfram (2002).

---

## 2.7 Bayesian Foundations and Probabilistic Programming

### Cox's Theorem

**Theorem 2.7.1 (Cox, 1946; Jaynes, 2003).** Any system of plausible reasoning that satisfies the following axioms:
1. Plausibility is represented by real numbers.
2. Qualitative correspondence with common sense (more evidence increases plausibility).
3. Consistency (equivalent states of knowledge yield the same plausibilities).

must be isomorphic to probability theory. Specifically, there exist functions $S$ and $F$ such that:

$$S(A|B) = P(A|B)^m$$

for some $m > 0$, where $P$ is a probability function and $S$ is the plausibility function.

**Implication:** Probability theory is not one of many possible frameworks for reasoning under uncertainty — it is the *unique* framework satisfying basic consistency requirements. Any AI system that reasons under uncertainty must, at some level, be computing probabilities.

### Probabilistic Programming

**Definition 2.7.1 (Probabilistic Program).** A *probabilistic program* is a program (in a Turing-complete language) augmented with two primitives:
1. **sample($D$):** Draw a random value from distribution $D$.
2. **observe($x$, $D$):** Condition on the observation that $x$ was drawn from $D$.

A probabilistic program defines a *generative model*: the joint distribution over all sampled and observed variables. *Inference* — computing the posterior distribution over latent variables given observations — is performed automatically by the runtime system.

**Theorem 2.7.2 (Probabilistic Programs as Solomonoff Approximation).** The prior distribution induced by a probabilistic program $P$ is:

$$\Pr[x | P] = \sum_{\text{traces } t : \text{output}(t) = x} \prod_{\text{sample } s \in t} p_s(v_s)$$

where the sum is over all execution traces that produce output $x$, and the product is over all sample statements in the trace. This is analogous to Solomonoff's prior $M(x) = \sum_{p:U(p)=x} 2^{-|p|}$ but with an explicit prior over programs (the programming language) instead of an implicit prior over bitstrings.

### Category-Theoretic Semantics

**Theorem 2.7.3 (Staton et al., 2016).** First-order probabilistic programs can be given denotational semantics in the category $\textbf{Meas}$ of measurable spaces and measurable functions, extended with:
- A probability monad $P: \textbf{Meas} \to \textbf{Meas}$ sending each measurable space $X$ to the space of probability measures on $X$
- A conditioning operation via disintegration

This connects probabilistic programming to category theory (Section 2.2), providing a mathematical bridge between compositional structure and probabilistic inference.

### Open Problems for AI

**Problem 2.7.A.** *Tractable universal inference.* Can we design a restricted probabilistic programming language where: (a) the language is expressive enough to model real-world generative processes; (b) posterior inference is tractable (polynomial time)?

**Problem 2.7.B.** *MDL over probabilistic programs.* Given data, find the *shortest* probabilistic program that generates it. This is the "practical Solomonoff induction" problem — a direct application of the compression-intelligence thesis.

**Key References:** Jaynes (2003), Goodman et al. (2008), Ghahramani (2015), Staton et al. (2016).

---

## 2.8 Symbolic AI Revisited: What Was Actually Right

### Exact vs. Approximate Compositionality

The core mathematical strength of symbolic AI:

**Definition 2.8.1 (Exact Compositionality).** A system is *exactly compositional* if the meaning of a compound expression is a *deterministic function* of the meanings of its parts and the rule of combination:

$$\llbracket f(a_1, \ldots, a_n) \rrbracket = F(\llbracket a_1 \rrbracket, \ldots, \llbracket a_n \rrbracket)$$

where $\llbracket \cdot \rrbracket$ is the interpretation function and $F$ is the semantic rule for $f$.

**Definition 2.8.2 (Approximate Compositionality).** Neural networks achieve only *approximate compositionality*:

$$\|\llbracket f(a_1, \ldots, a_n) \rrbracket - F_\theta(\llbracket a_1 \rrbracket, \ldots, \llbracket a_n \rrbracket)\| \leq \epsilon$$

where $\epsilon > 0$ depends on the model, training data, and the specific composition. As shown in Section 1.5, $\epsilon$ accumulates over multiple compositions.

### Term Rewriting Systems

**Definition 2.8.3 (Term Rewriting System).** A *term rewriting system* (TRS) $(\Sigma, R)$ consists of a signature $\Sigma$ (a set of function symbols with arities) and a set $R$ of rewrite rules $l \to r$ where $l$ and $r$ are terms over $\Sigma$.

*Computation* in a TRS is the repeated application of rewrite rules:

$$t_0 \to_{R} t_1 \to_{R} t_2 \to_{R} \ldots \to_{R} t_n$$

where $t_n$ is a *normal form* (no rule applies). A TRS is:
- **Terminating** if every reduction sequence is finite.
- **Confluent** if all reduction sequences from the same term lead to the same normal form.
- **Canonical** if it is both terminating and confluent — every term has a unique normal form.

**Theorem 2.8.1 (Knuth-Bendix, 1970).** Given a set of equations $E$, the Knuth-Bendix completion algorithm attempts to construct a canonical TRS equivalent to $E$. If it succeeds, it provides a decision procedure for the equational theory.

### Why Symbolic AI Failed (And What Was Right)

Symbolic AI failed not because of its mathematical framework, but because of three unsolved engineering problems:

1. **The Search Problem.** Finding proofs in expressive logics is undecidable (or NP-hard for propositional logic). Symbolic AI systems spent too much time searching.

2. **The Knowledge Acquisition Bottleneck.** Encoding human knowledge as formal rules is extremely labor-intensive. No automated method existed for extracting formal knowledge from the world.

3. **The Symbol Grounding Problem (Harnad, 1990).** Formal symbols have no intrinsic connection to the world. How does the symbol "cat" become connected to the concept of a cat?

None of these are problems with the *mathematics* of symbolic reasoning. They are problems with *implementing* symbolic reasoning at scale. The mathematical properties — exact compositionality, guaranteed consistency, transparent reasoning, zero-shot generalization to new compositions — are genuine advantages that no neural system has replicated.

### Algebraic Structures for Knowledge

Knowledge can be represented using algebraic structures:

- **Lattices:** Concept hierarchies form lattices under the "is-a" relation. The join $A \vee B$ is the most specific common generalization; the meet $A \wedge B$ is the most general common specialization.
- **Semirings:** Weighted knowledge (with degrees of certainty) can be represented over semirings $(S, +, \times, 0, 1)$ where $+$ combines evidence and $\times$ sequences reasoning steps.
- **Groups:** Symmetries of knowledge (transformations that preserve truth) form groups. Group actions on knowledge bases capture "viewpoint changes."

### Open Problems for AI

**Problem 2.8.A.** *Automated knowledge extraction as term rewriting.* Can we automatically extract a canonical term rewriting system from unstructured data? This would solve both the knowledge acquisition bottleneck and the search problem simultaneously.

**Problem 2.8.B.** *Algebraic grounding.* Can we define a mathematical notion of "grounding" as a homomorphism from a formal algebra of symbols to an algebra of perceptual features, such that the homomorphism condition guarantees that symbolic reasoning is faithful to perceptual reality?

**Key References:** Baader and Nipkow (1998), Garcez et al. (2009), Newell and Simon (1972), Harnad (1990).

---

*[End of Section 2]*
