

# Beyond Gradient Descent: A Mathematical Foundation for Intelligence Without Scale

---

## Section 3: Gap Analysis — Where Nobody is Looking

### 3.1 Methodology

The landscape of mathematical approaches to intelligence is vast, but its exploration has been profoundly uneven. Researchers within each tradition tend to develop their own frameworks in isolation, occasionally borrowing a technique or metaphor from a neighboring field but rarely attempting a systematic synthesis. The result is a patchwork of deep vertical shafts — Bayesian inference, deep learning, symbolic reasoning, topological data analysis — with almost no horizontal tunnels connecting them.

Our methodology is straightforward but, to our knowledge, has not been carried out at this level of rigor for AI-relevant mathematics. We consider eight mathematical frameworks, each with demonstrated or plausible relevance to intelligence:

1. **Algorithmic Information Theory (AIT)** — Kolmogorov complexity, Solomonoff induction, minimum description length
2. **Category Theory (CT)** — functors, natural transformations, adjunctions, topos theory
3. **Algebraic Topology (AT)** — homology, cohomology, homotopy, persistent homology
4. **Type Theory / Homotopy Type Theory (TT/HoTT)** — dependent types, identity types, univalence
5. **Free Energy Principle (FEP)** — variational free energy, active inference, Markov blankets
6. **Dynamical Systems Theory (DS)** — attractors, bifurcations, reservoir computing, Lyapunov exponents
7. **Bayesian / Probabilistic Methods (Bay)** — graphical models, variational inference, MCMC, PAC-Bayes
8. **Symbolic AI / Formal Logic (Sym)** — logic programming, automated theorem proving, knowledge representation

For each of the $\binom{8}{2} = 28$ pairwise intersections, we assess three dimensions:

**Existing Work Density.** We classify each intersection as:
- *Sparse*: Fewer than ~10 published papers directly addressing the intersection; no established subfield
- *Moderate*: A recognizable body of work (10–100 papers), possibly a few key contributors, but no textbook treatment
- *Rich*: An established subfield with textbooks, conferences, or widespread adoption

**AI Potential.** We assess the potential for the intersection to yield fundamentally new AI capabilities:
- *Low*: Incremental improvements to existing methods
- *Medium*: New capabilities in specific domains or meaningful efficiency gains
- *High*: Could enable qualitatively new forms of intelligence or resolve fundamental limitations of current approaches

**Tractability.** We estimate how accessible the intersection is to near-term research:
- *Low*: Requires major theoretical breakthroughs before any concrete results are possible
- *Medium*: Hard but specific problems can be formulated and attacked now
- *High*: Concrete results achievable within 1–2 years by a focused research effort

The assessment is based on a systematic literature review (using Google Scholar, arXiv, Semantic Scholar, and MathSciNet), consultation with the reference lists of major survey papers in each field, and our own analysis of the mathematical structures involved. We acknowledge that any such assessment involves judgment; we have erred on the side of classifying intersections as richer than they may be, so that the gaps we identify are conservative.

#### The Full Intersection Matrix

The following table presents our assessment. Each cell contains a triple (Existing Work / AI Potential / Tractability). The matrix is symmetric; we present the upper triangle.

| | **AIT** | **CT** | **AT** | **TT/HoTT** | **FEP** | **DS** | **Bay** | **Sym** |
|---|---|---|---|---|---|---|---|---|
| **AIT** | — | Sparse/High/Med | Sparse/High/Med | Sparse/High/Low | Moderate/Med/Med | Sparse/Med/High | Rich/Med/High | Moderate/Med/Med |
| **CT** | | — | Rich/Med/High | Rich/Med/Med | Sparse/High/Med | Sparse/Med/Med | Moderate/High/Med | Moderate/Med/Med |
| **AT** | | | — | Rich/Med/Med | Sparse/High/Med | Moderate/Med/High | Sparse/Med/Med | Sparse/High/Med |
| **TT/HoTT** | | | | — | Sparse/High/Low | Sparse/Med/Low | Sparse/High/Low | Rich/Med/High |
| **FEP** | | | | | — | Moderate/Med/High | Rich/Med/High | Sparse/Med/Med |
| **DS** | | | | | | — | Moderate/Med/High | Sparse/Med/Med |
| **Bay** | | | | | | | — | Rich/Med/High |
| **Sym** | | | | | | | | — |

Several observations emerge immediately:

1. **The diagonal of richness** runs along expected lines: CT+AT (algebraic topology is categorically native), TT+Sym (type theory emerged from logic), FEP+Bay (free energy is variational Bayes), Bay+Sym (probabilistic logic programming). These are well-explored.

2. **The sparse-but-high-potential cells** cluster in a distinctive pattern. The intersections involving AIT, the intersections of CT with FEP/DS, the intersections of AT with FEP/Sym, and the intersections of TT with FEP/Bay — these are precisely the cells where existing work is sparse but AI potential is high. These are the gaps.

3. **Tractability inversely correlates with novelty.** The richest intersections are also the most tractable (by definition — there is infrastructure). The sparsest intersections with highest potential tend to be medium tractability, meaning they are hard but not impossible.

We now examine the seven most promising gaps in detail.

---

### 3.2 The Seven Gaps

#### Gap 1: AIT + Category Theory — Categorical Kolmogorov Complexity

**The Mathematical Formulation.**

Classical Kolmogorov complexity is defined for strings: $K(x) = \min\{|p| : U(p) = x\}$, where $U$ is a universal Turing machine and $|p|$ denotes the length of program $p$. This measures the complexity of *objects*. But intelligence operates primarily on *relationships*, *transformations*, and *analogies* — which are naturally formalized as morphisms in categories. There is no established theory of the Kolmogorov complexity of a morphism, much less of a functor or natural transformation.

Let $\mathcal{C}$ be a category and let $f : A \to B$ be a morphism in $\mathcal{C}$. We seek to define the *categorical Kolmogorov complexity* $K_{\mathcal{C}}(f)$. The key insight is that we need a notion of "program" that is internal to the categorical structure.

**Definition 3.1 (Program Morphism).** Let $\mathcal{C}$ be a category with a designated object $\mathbf{Prog}$ (the "program object") and an evaluation morphism $\text{eval} : \mathbf{Prog} \times A \to B$. A *program for $f$* is a global element $p : \mathbf{1} \to \mathbf{Prog}$ such that the following diagram commutes:

$$\text{eval} \circ (p \times \text{id}_A) = f$$

That is, $p$ "encodes" $f$ as a particular element of the program object.

**Definition 3.2 (Categorical Kolmogorov Complexity).** Given a size function $|\cdot| : \text{Hom}(\mathbf{1}, \mathbf{Prog}) \to \mathbb{N}$ (measuring the "length" of a program element), define:

$$K_{\mathcal{C}}(f) = \min\{|p| : p \text{ is a program for } f\}$$

For this to be non-trivial, we need $\mathcal{C}$ to be sufficiently structured — at minimum, a cartesian closed category (so that we have internal hom-objects and can discuss evaluation). In a cartesian closed category, we can take $\mathbf{Prog} = B^A$ (the exponential object), and the evaluation morphism is the standard $\text{eval} : B^A \times A \to B$. Then $K_{\mathcal{C}}(f)$ measures the complexity of the element of $B^A$ that corresponds to $f$ under the adjunction $\text{Hom}(1, B^A) \cong \text{Hom}(A, B)$.

The critical question is the choice of size function $|\cdot|$. In classical AIT, the size function is bit-length on binary strings, and invariance theorem guarantees that the choice of universal machine affects complexity by at most an additive constant. We need a categorical analogue.

**Conjecture 3.1 (Categorical Invariance).** Let $\mathcal{C}$ and $\mathcal{D}$ be cartesian closed categories with designated program objects, and let $F : \mathcal{C} \to \mathcal{D}$ be a cartesian closed functor. Then there exists a constant $c_F$ (depending only on $F$) such that for every morphism $f$ in $\mathcal{C}$:

$$K_{\mathcal{D}}(F(f)) \leq K_{\mathcal{C}}(f) + c_F$$

This would be the categorical version of the classical invariance theorem and would establish that categorical Kolmogorov complexity is robust under change of "computational framework" (i.e., functor between CCCs).

**Why It Matters for AI.**

Current deep learning has no principled way to measure the complexity of *relationships*. A neural network can compress a dataset (autoencoders) or approximate a function (supervised learning), but it cannot measure how complex an *analogy* is — how complex the mapping "A is to B as C is to D" is. Categorical Kolmogorov complexity would provide exactly this.

Consider analogy-making, which Hofstadter (1995) argued is the core of cognition. An analogy between domain $\mathcal{C}$ (source) and domain $\mathcal{D}$ (target) is a functor $F : \mathcal{C} \to \mathcal{D}$. The quality of the analogy is inversely related to $K(F)$ — a good analogy is a simple functor (it maps structure to structure without requiring complex ad hoc adjustments). A poor analogy requires a complicated functor with many special cases.

This gives us a *formal, quantitative* theory of analogy quality. No such theory exists in the current AI literature. Gentner's (1983) structure-mapping theory is qualitative; vector-space analogies (Mikolov et al., 2013) are limited to linear relationships; and LLM-based analogy is opaque and unjustified.

**What Specifically Has Not Been Done.**

1. No formal definition of Kolmogorov complexity for morphisms in a category has been published, despite both AIT (Kolmogorov, 1965; Chaitin, 1966; Solomonoff, 1964) and category theory (Eilenberg & Mac Lane, 1945) being over 60 years old.

2. Yanofsky (2003) and Yanofsky & Mannucci (2019) have explored connections between category theory and computability, but not through the lens of Kolmogorov complexity. Baez & Stay (2010) established the Rosetta Stone between physics, topology, logic, and computation via category theory, but did not address information-theoretic measures.

3. Leinster (2021) has developed a categorical theory of *entropy* (the magnitude of a category), but this measures the "size" or "diversity" of a category as a whole, not the complexity of individual morphisms.

4. The MDL (Minimum Description Length) community (Rissanen, 1978; Grünwald, 2007) has not considered structured data in a categorical framework.

**The First Concrete Problem.**

*Problem 3.1:* Prove or disprove that $K_{\mathcal{C}}(f)$ is invariant (up to an additive constant) under equivalence of categories. That is, if $F : \mathcal{C} \to \mathcal{D}$ is an equivalence, show that $|K_{\mathcal{C}}(f) - K_{\mathcal{D}}(F(f))| \leq c$ for some constant $c$ depending only on $F$ and its pseudo-inverse $G$.

This is the minimal sanity check. If categorical Kolmogorov complexity is not invariant under equivalence, then it depends on the presentation of the category rather than its mathematical content, and it is not a useful notion. Classical Kolmogorov complexity passes this test (invariance under change of universal machine). The categorical version must pass the analogous test.

---

#### Gap 2: HoTT + Probabilistic Reasoning — Probabilistic Homotopy Type Theory

**The Mathematical Formulation.**

Homotopy Type Theory (HoTT) (Univalent Foundations Program, 2013) provides a foundation for mathematics in which types are spaces, terms are points, and identity proofs are paths. The identity type $\text{Id}_A(a, b)$ is the space of paths from $a$ to $b$ in the space $A$. Higher identity types yield higher-dimensional paths (homotopies, homotopies between homotopies, etc.). The univalence axiom states that equivalence of types is equivalent to identity of types: $(A \simeq B) \simeq (A =_{\mathcal{U}} B)$.

Probabilistic reasoning, on the other hand, operates with degrees of belief. A proposition is not simply true or false — it has a probability. Current approaches to probabilistic programming (Goodman et al., 2008; Wood et al., 2014; Carpenter et al., 2017) typically embed probability into a conventional programming language, without any deep interaction with type-theoretic structure.

We propose *Probabilistic Homotopy Type Theory* (ProbHoTT), in which:

1. **Types carry probability measures.** A type $A$ is equipped with a $\sigma$-algebra $\Sigma_A$ and a probability measure $\mu_A : \Sigma_A \to [0, 1]$. Formally, we work in the category of *measurable spaces* rather than sets. A term $a : A$ is a point in a probability space.

2. **Identity types are probabilistic paths.** The identity type $\text{Id}_A(a, b)$ is not merely a space of paths from $a$ to $b$ but a *probability distribution over paths*. The "probability that $a = b$" is:

$$\mathbb{P}[a =_A b] = \mu_{\text{Id}_A(a,b)}(\text{Id}_A(a,b))$$

When $\text{Id}_A(a,b)$ is inhabited with probability 1, we recover the standard HoTT identity type. When $\text{Id}_A(a,b)$ is inhabited with probability $p < 1$, we have *approximate identity* — $a$ and $b$ are "the same with confidence $p$."

3. **Proofs carry confidence.** A proof of a proposition $P$ (i.e., a term $t : P$) is equipped with a confidence $\alpha(t) \in [0, 1]$. The composition of proofs (transitivity of identity) combines confidences:

$$\alpha(t \cdot s) = \alpha(t) \cdot \alpha(s) \quad \text{(under independence)}$$

More generally, for dependent proofs, we need a coherent notion of conditional confidence.

4. **The Univalence Axiom becomes probabilistic.** The equivalence $(A \simeq B)$ has a probability, reflecting our confidence that two concepts are "the same." Formally:

$$\text{ProbUA}: \mathbb{P}[(A \simeq B)] = \mathbb{P}[(A =_{\mathcal{U}} B)]$$

This states that our confidence in two types being equal is exactly our confidence in there being an equivalence between them.

**Semantic Model.** The natural semantic model for ProbHoTT would be *probabilistic $\infty$-groupoids* — a simplicial set in which each simplex carries a probability weight, and the simplicial identities hold up to measure-zero corrections. Formally, we would work in the category of *measurable $\infty$-groupoids*, i.e., simplicial objects in the category of measurable spaces. Kan fibrations become *stochastic fibrations* — lifts exist with specified probability.

**Why It Matters for AI.**

The fundamental problem of AI reasoning is that the real world is both *logical* and *uncertain*. Bayesian approaches handle uncertainty beautifully but struggle with compositional, structured reasoning. Logical approaches handle structure beautifully but are brittle in the face of uncertainty. Every attempt to combine them (probabilistic logic programming, Markov logic networks, probabilistic soft logic) has been an ad hoc hybrid, bolting probability onto logic without deep mathematical integration.

ProbHoTT would provide a native framework in which:
- Reasoning with uncertain premises is type-checked, not ad hoc
- The "degree of similarity" between two concepts has a precise homotopy-theoretic meaning
- Analogical reasoning (identifying two types up to probabilistic equivalence) is formalized by the probabilistic univalence axiom
- Compositional reasoning with uncertainty propagation is a theorem, not an assumption

Consider a concrete example. A language model processes the sentence "The bank by the river was steep." It must determine that "bank" refers to a riverbank, not a financial institution. In ProbHoTT:
- $\text{Bank}_{\text{river}}$ and $\text{Bank}_{\text{finance}}$ are two types
- The context "by the river" provides a probabilistic path: $\mathbb{P}[\text{bank}_{\text{token}} =_{\text{Bank}} \text{Bank}_{\text{river}}] \approx 0.98$
- The predicate "was steep" is type-checked: $\text{steep} : \text{Bank}_{\text{river}} \to \text{Prop}$ is well-typed; $\text{steep} : \text{Bank}_{\text{finance}} \to \text{Prop}$ is not
- The type-checking *confirms* the probabilistic disambiguation

This tight integration of probability and type-checking is exactly what current AI lacks.

**What Specifically Has Not Been Done.**

1. No formal system combining HoTT with probability measures has been published. The closest work is that of Shan (2017) and Heunen et al. (2017) on probabilistic programming with categorical semantics, but this does not use HoTT's identity types or univalence.

2. The *cubical type theory* implementations (Cohen et al., 2015; Vezzosi et al., 2019) provide computational content for HoTT but have not been extended to probabilistic settings.

3. The measure-theoretic foundations of probability are well-understood categorically (Fritz, 2020; Cho & Jacobs, 2019), but the specific interaction with homotopy-theoretic structure is unexplored.

4. Dash et al. (2023) and others have explored probabilistic type theories, but without the homotopical component — they remain at the level of simple type theory.

**The First Concrete Problem.**

*Problem 3.2:* Construct a model of HoTT in which types are interpreted as measurable spaces (or probability spaces) and identity types are interpreted as spaces of "probabilistic paths," and verify that the resulting system satisfies a probabilistic analogue of the univalence axiom.

More precisely: define a model category structure on the category $\mathbf{Meas}$ of measurable spaces (or an appropriate subcategory) such that the resulting $\infty$-topos supports an interpretation of HoTT in which the identity types carry canonical probability measures. This is a concrete question with a definite answer — either such a model category structure exists, or it does not.

---

#### Gap 3: Free Energy Principle + Algebraic Topology — Topological Free Energy

**The Mathematical Formulation.**

The Free Energy Principle (Friston, 2010) states that self-organizing systems minimize variational free energy:

$$F = \mathbb{E}_{q(z)}[\ln q(z) - \ln p(z, x)] = D_{\text{KL}}(q(z) \| p(z|x)) - \ln p(x)$$

where $q(z)$ is the organism's approximate posterior (its "beliefs"), $p(z, x)$ is the generative model, $x$ is observed data, and $z$ are latent states. Minimizing $F$ is equivalent to minimizing surprise $-\ln p(x)$ while keeping beliefs close to the true posterior.

The fundamental limitation of this formulation is that $F$ is a *scalar*. It tells you *how much* your beliefs deviate from reality, but not *how* — not the *structure* of the deviation. Two configurations with the same free energy may represent qualitatively different kinds of error: one might have a topologically trivial belief manifold (simply connected, no holes) approximating a topologically complex reality, while another might have the right topology but wrong metric.

We propose extending the free energy functional to incorporate topological information via persistent homology.

Let $q$ and $p$ define probability distributions over a state space $\mathcal{Z}$. From each, we can construct a filtered simplicial complex:

- Let $Z_q = \{z_1, \ldots, z_n\}$ be a sample from $q$
- Construct the Vietoris-Rips complex $\text{VR}_\epsilon(Z_q)$ for each scale $\epsilon > 0$
- Compute the persistence diagram $\text{PD}(q) = \{(b_i, d_i)\}$, recording the birth and death of each topological feature
- Similarly for $p$, yielding $\text{PD}(p)$

**Definition 3.3 (Topological Free Energy).** Define the *topological free energy*:

$$F_{\text{top}} = \underbrace{\mathbb{E}_{q(z)}[\ln q(z) - \ln p(z, x)]}_{\text{standard free energy}} + \lambda \cdot \underbrace{d_B(\text{PD}(q), \text{PD}(p))}_{\text{topological discrepancy}}$$

where $d_B$ is the bottleneck distance (or Wasserstein distance) between persistence diagrams (Cohen-Steiner et al., 2007), and $\lambda > 0$ is a weighting parameter.

More precisely, we should define a *filtration-level* free energy. For each dimension $k \geq 0$, let $\beta_k^\epsilon(q)$ and $\beta_k^\epsilon(p)$ denote the $k$-th Betti numbers of the Vietoris-Rips complexes at scale $\epsilon$. Then define:

$$F_{\text{top}}^{(k)} = F + \lambda_k \int_0^\infty |\beta_k^\epsilon(q) - \beta_k^\epsilon(p)|^2 \, d\epsilon$$

This penalizes mismatches in the number of $k$-dimensional "holes" at each scale. The total topological free energy is:

$$F_{\text{top}} = F + \sum_{k=0}^{K} \lambda_k \int_0^\infty |\beta_k^\epsilon(q) - \beta_k^\epsilon(p)|^2 \, d\epsilon$$

**Active Inference with Topology.** Under standard active inference (Friston et al., 2017), an agent selects actions $a$ to minimize expected free energy:

$$G(a) = \mathbb{E}_{\tilde{q}(z|a)}[F]$$

With topological free energy, the agent selects actions that minimize:

$$G_{\text{top}}(a) = \mathbb{E}_{\tilde{q}(z|a)}\left[F + \sum_k \lambda_k \int_0^\infty |\beta_k^\epsilon(q(\cdot|a)) - \beta_k^\epsilon(p)|^2 \, d\epsilon\right]$$

This means the agent actively seeks information to correct *topological* errors in its model — it explores to discover whether the environment has "holes," "loops," or "voids" that its model is missing.

**Why It Matters for AI.**

Consider an agent navigating a building. The standard FEP agent minimizes its surprise about sensory observations. But it has no explicit incentive to discover the *topology* of the building — whether there are loops in the corridor structure, inaccessible rooms (holes in the accessible space), or multiple floors (higher-dimensional structure). A topological FEP agent would be driven to explore until its internal model has the *same topological structure* as the environment, not merely the same statistical properties.

More abstractly, "conceptual surprise" (encountering an idea that restructures your understanding) is topological — it changes the connectivity of your concept space, creating or destroying "holes" in your knowledge. "Perceptual surprise" (encountering an unexpected stimulus) is metric — it is a deviation within an existing topological structure. Current FEP cannot distinguish these; topological FEP can.

**What Specifically Has Not Been Done.**

1. No formulation of free energy incorporating persistent homology has been published, despite the FEP community (Friston, 2010, 2019; Parr et al., 2022) and the TDA community (Carlsson, 2009; Ghrist, 2008; Edelsbrunner & Harer, 2010) both being highly active.

2. Persistent homology has been applied as a *feature* for machine learning (Hensel et al., 2021), but not as a *component of the objective function* for active inference.

3. The stability theorems for persistence diagrams (Cohen-Steiner et al., 2007) guarantee that $d_B(\text{PD}(q), \text{PD}(p))$ is continuous in $q$ and $p$ (under appropriate metrics), which is essential for gradient-based optimization. But the specific optimization landscape of $F_{\text{top}}$ has not been studied.

4. Topological approaches to dynamical systems (e.g., conley index theory) and to Bayesian inference (e.g., topological sensitivity analysis) exist but have not been connected to free energy minimization.

**The First Concrete Problem.**

*Problem 3.3:* Show that $F_{\text{top}}$ reduces to the standard free energy $F$ when the topological structure is trivial (i.e., when both $q$ and $p$ are supported on contractible subsets of $\mathcal{Z}$ at all scales). Formally: if $\text{PD}(q) = \text{PD}(p) = \emptyset$ for all $k \geq 1$ and at all scales $\epsilon$, then $F_{\text{top}} = F$.

This is straightforward from the definition but must be verified carefully to ensure the integral terms vanish properly and that the topological penalty does not introduce spurious effects in the trivial case.

---

#### Gap 4: Reservoir Computing + Formal Language Theory — Dynamical Computation Theory

**The Mathematical Formulation.**

Reservoir computing (Jaeger, 2001; Maass et al., 2002) uses a fixed, randomly initialized dynamical system (the "reservoir") as a computational substrate, training only a linear readout layer. The reservoir performs a nonlinear, high-dimensional embedding of the input signal; the readout extracts relevant information. The key feature is that the dynamics are *not learned* — only the readout is.

Let the reservoir be described by a discrete-time dynamical system:

$$\mathbf{x}(t+1) = f(\mathbf{W} \mathbf{x}(t) + \mathbf{W}_{\text{in}} \mathbf{u}(t))$$

where $\mathbf{x}(t) \in \mathbb{R}^N$ is the state, $\mathbf{u}(t) \in \Sigma$ is the input (drawn from an alphabet $\Sigma$), $\mathbf{W} \in \mathbb{R}^{N \times N}$ is the recurrent weight matrix, $\mathbf{W}_{\text{in}} \in \mathbb{R}^{N \times |\Sigma|}$ is the input weight matrix, and $f$ is a pointwise nonlinearity (e.g., $\tanh$).

Now consider the Chomsky hierarchy of formal languages:
- **Type 3 (Regular):** Recognized by finite automata. Characterized by the Myhill-Nerode theorem: a language $L$ is regular if and only if the equivalence relation $\sim_L$ (where $x \sim_L y$ iff for all $z$, $xz \in L \Leftrightarrow yz \in L$) has finitely many classes.
- **Type 2 (Context-Free):** Recognized by pushdown automata. Characterized by the Chomsky-Schützenberger theorem relating CFLs to Dyck languages.
- **Type 1 (Context-Sensitive):** Recognized by linear bounded automata.
- **Type 0 (Recursively Enumerable):** Recognized by Turing machines.

The question is: *What formal languages can a reservoir dynamical system recognize, as a function of the reservoir's dynamical properties?*

**Definition 3.4 (Reservoir Language).** Given a reservoir $(f, \mathbf{W}, \mathbf{W}_{\text{in}})$ and a linear readout $\mathbf{w}_{\text{out}} \in \mathbb{R}^N$, define the *reservoir language*:

$$L_R = \{u_1 u_2 \cdots u_T \in \Sigma^* : \mathbf{w}_{\text{out}}^\top \mathbf{x}(T) > 0\}$$

where $\mathbf{x}(T)$ is the reservoir state after processing the string $u_1 \cdots u_T$ from the initial state $\mathbf{x}(0) = \mathbf{0}$.

Let $\mathcal{L}(R)$ denote the class of all languages recognizable by reservoir $R$ (over all possible linear readouts), and let $\mathcal{L}(N, \rho)$ denote the class of languages recognizable by reservoirs with $N$ nodes and spectral radius $\rho(\mathbf{W}) = \rho$.

**Conjecture 3.2 (Dynamical Chomsky Hierarchy).**
1. If $\rho < 1$ (echo state property, contractive regime), then $\mathcal{L}(N, \rho) \subseteq \text{Regular}$ for finite $N$.
2. If $\rho = 1$ (edge of chaos), then $\mathcal{L}(N, 1)$ contains some non-regular languages for sufficiently large $N$.
3. If the reservoir is augmented with a continuous-valued "stack" (a delay line or integrator), then $\mathcal{L}(N, \rho) \supseteq \text{CFL}$ for appropriate $\rho$.

More precisely, we conjecture that the maximal Lyapunov exponent $\lambda_{\max}$ of the driven reservoir governs the computational class:
- $\lambda_{\max} < 0$ (contractive): Regular languages only
- $\lambda_{\max} \approx 0$ (edge of chaos): Context-free languages accessible
- $\lambda_{\max} > 0$ (chaotic): In principle, more powerful, but the chaotic sensitivity makes reliable readout impossible without careful design

**Why It Matters for AI.**

Transformers achieve state-of-the-art performance on language tasks but require massive computation (billions of parameters, quadratic attention). If dynamical systems can inherently recognize complex formal languages, then the computational machinery for parsing, syntax analysis, and structured sequence processing may not need to be *learned* — it may be a *natural property* of the dynamics, available for free.

This connects to the broader theme: instead of training a large model to simulate computation, use a small dynamical system that *is* computational. Reservoir computing has already demonstrated this principle for simple tasks (time series prediction, spoken digit recognition), but the theoretical limits — what *can* be computed dynamically, and what *cannot* — remain poorly understood.

**What Specifically Has Not Been Done.**

1. Tino & Hammer (2003) showed that echo state networks with sigmoidal activation can approximate any fading-memory filter, but this is a function-approximation result, not a formal language result. It does not address the Chomsky hierarchy.

2. Cabessa & Siegelmann (2014) showed that recurrent neural networks with real-valued weights can simulate Turing machines, but this requires infinite precision — it is an idealization, not practically relevant.

3. Büsing et al. (2010) studied the edge of chaos in reservoir computing and showed improved performance near $\lambda_{\max} \approx 0$, but did not connect this to formal language-theoretic concepts.

4. Merrill (2019) and Merrill et al. (2020) analyzed the formal language recognition capabilities of transformers and RNNs, but not of reservoir computing systems with fixed dynamics.

5. The connection between Lyapunov exponents and computational complexity class is, to our knowledge, completely unexplored.

**The First Concrete Problem.**

*Problem 3.4:* Prove that a contractive echo state network ($\rho < 1$, finite $N$) with linear readout can recognize all regular languages but no non-regular languages. Specifically, show that the reservoir state $\mathbf{x}(T)$ is a linear function of a finite window of past inputs (in the limit $\rho \to 0$) or a decaying combination of all past inputs, and that this is sufficient for exactly the class of regular languages.

The forward direction (reservoir can simulate any DFA) should follow from encoding the DFA states as distinct reservoir states and showing the dynamics can implement the transition function. The reverse direction (reservoir cannot recognize non-regular languages) should follow from the fading memory property: a contractive reservoir cannot remember the full history, and recognizing non-regular languages like $\{a^n b^n : n \geq 0\}$ requires unbounded memory.

---

#### Gap 5: Compression + Program Synthesis — Algebraic Program Synthesis

**The Mathematical Formulation.**

Program synthesis (Gulwani et al., 2017) seeks to automatically construct a program that satisfies a given specification (input-output examples, logical specification, or natural language description). Current approaches fall into three categories: enumerative search (slow but complete), neural synthesis (fast but unreliable), and constraint-based synthesis (e.g., SyGuS). All struggle with scalability.

We propose exploiting the *algebraic structure* of the program space to make synthesis tractable. The core idea: if the target domain has known algebraic identities, then the program search space can be quotiented by these identities, yielding an exponentially smaller search space.

**Definition 3.5 (Algebraic Program Space).** Let $(A, \text{ops})$ be an algebraic structure, where $A$ is a carrier set and $\text{ops} = \{\sigma_1, \ldots, \sigma_k\}$ is a set of operations with specified arities. The *free algebra* $\text{Free}(A, \text{ops})$ is the set of all terms (syntax trees) built from elements of $A$ using operations in $\text{ops}$. This is the space of all programs over the domain.

Now let $\equiv$ be a congruence relation on $\text{Free}(A, \text{ops})$ generated by a set of algebraic identities $\mathcal{E}$ (e.g., commutativity: $x + y \equiv y + x$; associativity: $(x + y) + z \equiv x + (y + z)$; distributivity, etc.). The *quotient algebra* is:

$$\text{Quot}(A, \text{ops}, \mathcal{E}) = \text{Free}(A, \text{ops}) / \equiv$$

**Definition 3.6 (Algebraic Program Synthesis).** Given input-output examples $\{(x_i, y_i)\}_{i=1}^m$ and an algebraic domain $(A, \text{ops}, \mathcal{E})$, find the shortest equivalence class $[t] \in \text{Quot}(A, \text{ops}, \mathcal{E})$ such that $\llbracket t \rrbracket(x_i) = y_i$ for all $i$, where $\llbracket t \rrbracket$ denotes the denotation (evaluation) of the term $t$.

The key insight is that $|\text{Quot}(A, \text{ops}, \mathcal{E})|$ can be exponentially smaller than $|\text{Free}(A, \text{ops})|$ at any given depth. For example, consider arithmetic expressions over $\{+, \times\}$ with $n$ variables. The number of syntax trees of depth $d$ grows exponentially in $d$, but the number of equivalence classes modulo commutativity and associativity grows only polynomially (since each class corresponds to a multiset of factors, not an ordered tree).

**Theorem 3.1 (Informal).** Let $D_d$ denote the number of distinct binary trees of depth $\leq d$ over $n$ leaves, and let $Q_d$ denote the number of equivalence classes of such trees under commutativity and associativity of both $+$ and $\times$. Then:

$$D_d = \Omega(4^d) \quad \text{but} \quad Q_d = O(n^{2^d})$$

While both are exponential in $d$, the base is radically different: $D_d$ grows as $4^d$ regardless of $n$, while $Q_d$ grows polynomially in $n$ for each fixed $d$. For small $d$ and moderate $n$ (the typical case in synthesis), this is an enormous reduction.

**Connection to Compression.** The link to AIT is direct: algebraic program synthesis is searching for the *shortest program* in a structured program space. The algebraic identities serve as a "compression scheme" for programs — two programs that are algebraically equivalent are treated as the same, reducing redundancy.

Formally, define the *algebraic Kolmogorov complexity*:

$$K_{\mathcal{E}}(y|x) = \min\{|[t]| : t \in \text{Free}(A, \text{ops}), \, \llbracket t \rrbracket(x) = y\}$$

where $|[t]|$ is the size of the canonical representative of the equivalence class $[t]$ (e.g., the shortest element). This is a refinement of conditional Kolmogorov complexity that exploits domain structure.

**Why It Matters for AI.**

Neural networks learn functions by gradient descent on a loss landscape. This is domain-agnostic: the network has no knowledge of the algebraic structure of the domain. A neural network learning arithmetic must discover commutativity, associativity, and distributivity from examples — it has no way to exploit the fact that these are known algebraic laws.

Algebraic program synthesis, by contrast, bakes in known structure and searches only over the *genuinely novel* aspects of the target function. This should yield:
- Dramatically better sample efficiency (fewer examples needed)
- Perfect generalization to unseen inputs (a program, once found, is correct by construction)
- Transparency (the program is inspectable; every step can be verified)

This is particularly relevant for mathematical reasoning, where LLMs fail precisely because they approximate algebraic computation with statistical patterns.

**What Specifically Has Not Been Done.**

1. The term-rewriting and equational reasoning communities (Baader & Nipkow, 1998) have studied quotient algebras extensively but have not connected them to program synthesis or Kolmogorov complexity.

2. DreamCoder (Ellis et al., 2021) learns a library of program components from examples, achieving a form of compression, but does not exploit algebraic identities — its compression is purely empirical, not algebraic.

3. The Knuth-Bendix completion algorithm (Knuth & Bendix, 1970) provides a procedure for deciding equality in quotient algebras, but its application to program synthesis (using it to prune the search space) has not been systematically explored.

4. Levin search (Levin, 1973) is optimal up to a multiplicative constant but intractable in practice. No one has analyzed how algebraic structure affects the constant — specifically, whether quotienting by algebraic identities can make Levin search practical for specific domains.

**The First Concrete Problem.**

*Problem 3.5:* For the domain of arithmetic expressions over $\{+, \times, -, \div\}$ with $n$ variables and depth $\leq d$, compute the exact (or tight asymptotic) ratio:

$$R(n, d) = \frac{|\text{Free}(\{+, \times, -, \div\}, \text{Var}_n, d)|}{|\text{Quot}(\{+, \times, -, \div\}, \text{Var}_n, d, \mathcal{E}_{\text{ring}})|} $$

where $\mathcal{E}_{\text{ring}}$ denotes the ring axioms (commutativity, associativity, distributivity, identity, inverse for $+$). Show that $R(n, d) = \Omega(c^d)$ for some $c > 1$, i.e., the algebraic quotienting provides exponential compression of the search space.

---

#### Gap 6: Sheaf Theory + Knowledge Representation — Sheaf-Theoretic Reasoning

**The Mathematical Formulation.**

A sheaf is a mathematical structure that tracks how local information glues together into global information. Formally, let $X$ be a topological space, and let $\text{Open}(X)$ be the poset of open sets of $X$ ordered by inclusion. A *presheaf* $\mathcal{F}$ on $X$ is a contravariant functor $\mathcal{F} : \text{Open}(X)^{\text{op}} \to \mathbf{Set}$, assigning to each open set $U$ a set $\mathcal{F}(U)$ (the "sections over $U$") and to each inclusion $U \subseteq V$ a restriction map $\text{res}_{V,U} : \mathcal{F}(V) \to \mathcal{F}(U)$.

A presheaf is a *sheaf* if it satisfies two additional conditions:
1. **Locality (Separation):** If two global sections agree on every element of an open cover, they are equal.
2. **Gluing:** If local sections on an open cover agree on overlaps, they glue to a unique global section.

We propose modeling knowledge as a sheaf on a *context space*.

**Definition 3.7 (Context Space).** A *context space* $(X, \tau)$ is a topological space where:
- Points $x \in X$ represent specific contexts (a conversation topic, a time period, a domain of discourse)
- Open sets $U \in \tau$ represent ranges of related contexts
- The topology $\tau$ encodes which contexts are "nearby" (overlapping, related)

**Definition 3.8 (Knowledge Sheaf).** A *knowledge sheaf* $\mathcal{K}$ on a context space $(X, \tau)$ is a sheaf of sets (or of logical theories) such that:
- $\mathcal{K}(U)$ is the set of knowledge claims valid in context $U$
- The restriction maps $\text{res}_{V,U} : \mathcal{K}(V) \to \mathcal{K}(U)$ specialize knowledge from a broader context $V$ to a narrower context $U \subseteq V$
- The sheaf condition ensures: (a) knowledge valid in every sub-context of $U$ is valid in $U$; (b) locally consistent knowledge can be globalized

**Cohomological Obstruction.** The key mathematical tool is *sheaf cohomology*. The cohomology groups $H^n(X, \mathcal{K})$ measure the obstructions to globalizing local information:

- $H^0(X, \mathcal{K}) = \Gamma(X, \mathcal{K})$ is the space of *global sections* — knowledge that is consistent across all contexts.
- $H^1(X, \mathcal{K})$ measures the obstruction to gluing local sections — it detects *inconsistencies* between knowledge in overlapping contexts that prevent global consistency.
- Higher cohomology groups $H^n(X, \mathcal{K})$ for $n \geq 2$ detect higher-order obstructions — inconsistencies in the ways that inconsistencies relate to each other.

**Concretely:** If $H^1(X, \mathcal{K}) \neq 0$, then there exist local knowledge claims that are individually consistent in their respective contexts, and pairwise consistent on overlaps, but *cannot* be assembled into a single globally consistent knowledge base. This is precisely the mathematical formalization of a *knowledge paradox* or *contextual contradiction*.

The connection to Čech cohomology makes this computationally tractable. Given an open cover $\{U_i\}$ of $X$, the Čech complex is:

$$\check{C}^0 = \prod_i \mathcal{K}(U_i), \quad \check{C}^1 = \prod_{i < j} \mathcal{K}(U_i \cap U_j), \quad \check{C}^2 = \prod_{i < j < k} \mathcal{K}(U_i \cap U_j \cap U_k), \ldots$$

with coboundary maps $\delta^n : \check{C}^n \to \check{C}^{n+1}$ defined by the alternating restriction maps. Then $\check{H}^n(X, \mathcal{K}) = \ker \delta^n / \text{im} \, \delta^{n-1}$.

**Why It Matters for AI.**

Knowledge representation is a foundational problem in AI. Current approaches fall into three categories:
1. *Knowledge graphs* (RDF, OWL): Flat structures with no notion of context or scope
2. *Neural embeddings*: Dense vectors that capture similarity but not logical structure
3. *Logic programs* (Prolog, Datalog): Precise but brittle, with no native notion of context

All three struggle with *contextual knowledge* — knowledge that is true in some contexts but not others. "Water boils at 100°C" is true at sea level but not at altitude. "The capital of Germany is Bonn" was true before 1990 and false after. "Electrons are particles" is true in some experimental contexts and false in others.

Sheaf-theoretic reasoning provides a mathematically rigorous framework for context-dependent knowledge, with cohomology giving an automatic, algebraic tool for detecting inconsistencies.

Crucially, this connects to Abramsky & Brandenburger's (2011) work on contextuality in quantum mechanics, where they showed that quantum nonlocality can be characterized as non-trivial sheaf cohomology on a space of measurement contexts. If language and reasoning exhibit similar contextuality — and the ubiquity of context-dependence in natural language strongly suggests they do — then sheaf cohomology may be equally powerful for reasoning systems.

**What Specifically Has Not Been Done.**

1. Abramsky & Brandenburger (2011) developed sheaf-theoretic contextuality for quantum mechanics, but the application to AI knowledge representation has not been developed.

2. Goguen (1992) proposed sheaf semantics for programming languages, but this addressed type systems, not knowledge representation.

3. Robinson (2014) developed *cellular sheaves* and their cohomology as a tool for data analysis, but did not apply them to logical reasoning or knowledge bases.

4. Breiner et al. (2014) explored category theory for knowledge representation in the context of ontology integration, but did not use sheaf cohomology.

5. The connection between $H^1(X, \mathcal{K}) \neq 0$ and *contextual contradictions* in a knowledge base has not been formalized or exploited for inconsistency detection.

**The First Concrete Problem.**

*Problem 3.6:* Construct a sheaf-theoretic formalization of a Prolog-style knowledge base and show that:
1. Horn clause resolution corresponds to computing global sections (elements of $H^0$)
2. Prolog's failure-as-negation corresponds to the non-existence of global sections extending a given local section
3. Detect a class of Prolog programs whose inconsistency is captured by $H^1 \neq 0$ but is missed by standard Prolog resolution (which would loop or fail silently)

This would demonstrate that sheaf cohomology provides strictly more information about a knowledge base than standard logical reasoning.

---

#### Gap 7: Geometric (Clifford) Algebra + Computation — Geometric Computation

**The Mathematical Formulation.**

Geometric algebra (GA), also known as Clifford algebra, is a mathematical framework that unifies and generalizes real numbers, complex numbers, quaternions, and the exterior algebra into a single coherent system (Hestenes, 1966; Doran & Lasenby, 2003). Given a vector space $V$ with a quadratic form $Q$, the Clifford algebra $\text{Cl}(V, Q)$ is the quotient of the tensor algebra $T(V)$ by the relation $v \otimes v = Q(v) \cdot 1$ for all $v \in V$.

For $V = \mathbb{R}^n$ with the standard inner product, $\text{Cl}(\mathbb{R}^n)$ (often denoted $\text{Cl}_{n,0}$) is a $2^n$-dimensional algebra with basis elements:

$$1, \quad e_1, \ldots, e_n, \quad e_1 e_2, \ldots, e_{n-1} e_n, \quad \ldots, \quad e_1 e_2 \cdots e_n$$

These basis elements represent: scalars (grade 0), vectors (grade 1), bivectors (grade 2), ..., up to the pseudoscalar (grade $n$). The *geometric product* $ab$ of two elements combines the inner product (grade-lowering) and outer product (grade-raising):

$$ab = a \cdot b + a \wedge b$$

where $a \cdot b = \frac{1}{2}(ab + ba)$ is the symmetric (inner) part and $a \wedge b = \frac{1}{2}(ab - ba)$ is the antisymmetric (outer) part.

The fundamental computational advantage of GA is that *all geometric transformations are algebraic operations*. Rotations, reflections, projections, and inversions in arbitrary dimensions are all expressed as products of vectors:

- **Reflection** of $x$ in the hyperplane normal to $n$: $x \mapsto -n x n^{-1}$
- **Rotation** of $x$ by angle $\theta$ in the plane of bivector $B$: $x \mapsto e^{-B\theta/2} \, x \, e^{B\theta/2}$
- **Projection** of $x$ onto subspace spanned by blade $A$: $x \mapsto (x \cdot A) A^{-1}$

All of these are simple algebraic operations — no matrices, no coordinate systems, no special cases for different dimensions.

**Definition 3.9 (Geometric Computation Model).** A *geometric computation* is a sequence of geometric algebra operations (geometric products, grade projections, inversions) applied to an input multivector $X \in \text{Cl}(V, Q)$, producing an output multivector $Y$. The *complexity* of a geometric computation is the number of geometric products required.

**Conjecture 3.3 (Geometric Efficiency).** For problems involving geometric transformations (rotations, reflections, projections) in $\mathbb{R}^n$:
1. Geometric computations require $O(1)$ operations (independent of $n$) for single transformations
2. Matrix computations require $O(n^2)$ operations for the same transformations
3. The advantage grows with $n$: composing $k$ transformations requires $O(k)$ geometric products vs. $O(kn^3)$ matrix multiplications (or $O(kn^{2.37})$ with fast algorithms)

**Why It Matters for AI.**

Neural networks fundamentally operate on matrices. Every layer is a matrix multiplication followed by a nonlinearity. But many computations that AI systems must perform — reasoning about spatial relationships, understanding rotations and symmetries, composing transformations — are *geometric* in nature. Representing these as matrices is like writing poetry in machine code: it works, but it obscures the structure.

Specific applications:

1. **Equivariant neural networks:** Current equivariant architectures (Cohen & Welling, 2016; Weiler et al., 2018) use group-theoretic constructions to build in symmetries. GA provides a *native* framework for equivariance: the geometric product automatically respects the symmetries of the underlying space.

2. **3D vision and robotics:** Transformations in 3D space (rotations, translations, dilations) are naturally expressed in the conformal geometric algebra $\text{Cl}_{4,1}$, where even translations become rotations (in a higher-dimensional space). This eliminates the gimbal lock problem of Euler angles and the four-dimensionality constraints of quaternions.

3. **Abstract reasoning:** If we can define "geometric" operations on abstract concept spaces (where "rotation" means "change of perspective" and "reflection" means "negation" or "dual"), then GA provides a computational framework for structured reasoning.

**What Specifically Has Not Been Done.**

1. Ruhe et al. (2023) and Brehmer et al. (2023) have begun incorporating geometric algebra into neural network architectures, demonstrating improved performance on physical simulation tasks. But this work uses GA as a *representation* within standard neural network training, not as an *alternative computational substrate*.

2. The computational complexity of geometric algebra operations, compared to matrix operations for the same tasks, has not been systematically analyzed. Conjecture 3.3 above is, to our knowledge, not established in the literature.

3. The connection between GA and formal computation models (Turing machines, lambda calculus, etc.) is unexplored. Is $\text{Cl}(\mathbb{R}^n)$ Turing-complete for some $n$? If so, what is the minimal $n$?

4. Using GA for non-geometric computations (string processing, graph algorithms, logical reasoning) by embedding these into geometric spaces has not been investigated.

**The First Concrete Problem.**

*Problem 3.7:* For the problem of composing $k$ rotations in $\mathbb{R}^n$, prove a formal separation between the geometric algebra approach (rotor composition: $R = R_k R_{k-1} \cdots R_1$ where each $R_i \in \text{Spin}(n) \subset \text{Cl}_{n,0}$) and the matrix approach (matrix multiplication: $M = M_k M_{k-1} \cdots M_1$ where each $M_i \in \text{SO}(n)$). Specifically, show that the number of scalar multiplications required is $O(k \cdot 2^n)$ for the rotor approach and $O(k \cdot n^{\omega})$ for the matrix approach, where $\omega$ is the matrix multiplication exponent. For $n$ small (which is the practical case), demonstrate the concrete constant-factor advantages.

Note: for $n \leq 5$, the Clifford algebra $\text{Cl}_{n,0}$ has dimension $\leq 32$, while $\text{SO}(n)$ matrices have $n^2 \leq 25$ entries but composition requires $O(n^3)$ multiplications. The break-even point and practical advantages need to be precisely characterized.

---

### 3.3 Summary of the Gap Analysis

The seven gaps identified above share several features:

1. **Each gap lies at the intersection of mature fields.** AIT, category theory, algebraic topology, type theory, and the other frameworks are all well-developed with deep bodies of work. The gaps exist not because the mathematics is immature but because the communities have not talked to each other.

2. **Each gap has a concrete, attackable first problem.** We have not identified vague "areas for future work" but specific mathematical problems with definite answers. This is essential for making progress: a research agenda without concrete problems is a wish list.

3. **The gaps are not independent.** Categorical Kolmogorov complexity (Gap 1) is related to algebraic program synthesis (Gap 5) through the concept of compression in structured spaces. Topological free energy (Gap 3) connects to sheaf-theoretic reasoning (Gap 6) through the use of cohomological methods. Probabilistic HoTT (Gap 2) provides a foundation for type-theoretic language understanding that could interface with sheaf-theoretic reasoning. These connections are the subject of Section 5.

4. **All gaps point toward the same meta-question:** What is the right mathematical framework for capturing the *structure* of intelligence, as opposed to approximating it with brute-force function approximation? The current deep learning paradigm answers this question with "there is no structure; scale is all you need." Our analysis suggests this is not merely wrong but mathematically impoverished — the structure is there, waiting to be formalized, and the tools for doing so already exist.

---

## Section 4: Proposed Research Directions

We now develop six concrete research programs, each targeting one or more of the gaps identified in Section 3. For each direction, we provide: a precise goal, formal mathematical definitions and conjectures, specific problems to attack (in sequence), success criteria, difficulty estimates, and dependencies on other directions.

### Direction 1: Categorical Compression Theory

**Goal.** Develop a theory of Kolmogorov complexity for morphisms in categories, yielding a principled framework for measuring the complexity of relationships, transformations, and analogies between structured objects.

#### 4.1.1 Mathematical Formulation

We work in the setting of cartesian closed categories (CCCs), which provide the minimal structure needed for an internal notion of computation (Lambek & Scott, 1986).

**Definition 4.1 (Computational Category).** A *computational category* is a tuple $(\mathcal{C}, \mathbf{Prog}, \text{eval}, |\cdot|)$ where:
1. $\mathcal{C}$ is a cartesian closed category
2. $\mathbf{Prog}$ is a designated object (the "program object") equipped with a natural family of evaluation morphisms $\text{eval}_{A,B} : \mathbf{Prog} \times A \to B$ for each pair of objects $A, B$
3. $|\cdot| : \text{Hom}(\mathbf{1}, \mathbf{Prog}) \to \mathbb{N}$ is a "size" function on global elements of $\mathbf{Prog}$
4. The system is *universal*: for every morphism $f : A \to B$, there exists a global element $p : \mathbf{1} \to \mathbf{Prog}$ such that $\text{eval}_{A,B} \circ (p \times \text{id}_A) = f$

**Remark.** Condition (4) is the categorical analogue of the universality of a Turing machine. It ensures that $\mathbf{Prog}$ is "powerful enough" to encode every morphism in $\mathcal{C}$.

**Definition 4.2 (Categorical Kolmogorov Complexity).** In a computational category $(\mathcal{C}, \mathbf{Prog}, \text{eval}, |\cdot|)$, the *categorical Kolmogorov complexity* of a morphism $f : A \to B$ is:

$$K_{\mathcal{C}}(f) = \min\{|p| : p : \mathbf{1} \to \mathbf{Prog}, \, \text{eval}_{A,B} \circ (p \times \text{id}_A) = f\}$$

**Definition 4.3 (Functorial Complexity).** For a functor $F : \mathcal{C} \to \mathcal{D}$ between computational categories, define the *complexity of $F$* as:

$$K(F) = \min\{|q| : q \text{ encodes the action of } F \text{ on objects and morphisms}\}$$

More precisely, $q$ must encode: (a) a function $F_0 : \text{Ob}(\mathcal{C}) \to \text{Ob}(\mathcal{D})$, and (b) for each morphism $f : A \to B$ in $\mathcal{C}$, a way to compute $F(f) : F(A) \to F(B)$ from any program for $f$. This requires a more detailed formalization involving a "functor program" that interacts with both computational categories.

#### 4.1.2 Core Conjectures

**Conjecture 4.1 (Categorical Invariance Theorem).** Let $(\mathcal{C}, \mathbf{Prog}_\mathcal{C}, \text{eval}_\mathcal{C}, |\cdot|_\mathcal{C})$ and $(\mathcal{D}, \mathbf{Prog}_\mathcal{D}, \text{eval}_\mathcal{D}, |\cdot|_\mathcal{D})$ be computational categories, and let $F : \mathcal{C} \to \mathcal{D}$ be a cartesian closed functor. Then there exists a constant $c_F$ depending only on $F$ such that for every morphism $f$ in $\mathcal{C}$:

$$K_{\mathcal{D}}(F(f)) \leq K_{\mathcal{C}}(f) + c_F$$

**Conjecture 4.2 (Functorial Subadditivity).** For composable functors $F : \mathcal{C} \to \mathcal{D}$ and $G : \mathcal{D} \to \mathcal{E}$:

$$K(G \circ F) \leq K(G) + K(F) + O(1)$$

This says that the complexity of a composed functor is at most the sum of the complexities of its components — analogous to the subadditivity of Kolmogorov complexity for strings ($K(xy) \leq K(x) + K(y) + O(\log(\min(K(x), K(y))))$).

**Conjecture 4.3 (Complexity of Natural Transformations).** For natural transformations $\eta : F \Rightarrow G$ between functors $F, G : \mathcal{C} \to \mathcal{D}$, define $K(\eta)$ as the minimum size of a program that, given an object $A$ of $\mathcal{C}$, produces the component $\eta_A : F(A) \to G(A)$. Then the naturality condition (the requirement that $\eta$ commutes with all morphisms) places structural constraints on $K(\eta)$:

$$K(\eta) \leq K(G) + K(F) + O(1)$$

That is, a natural transformation between two functors cannot be more complex than the functors it relates.

#### 4.1.3 First Problem: Invariance Under Equivalence

*Problem 4.1:* Prove Conjecture 4.1 in the special case where $F$ is an equivalence of categories.

**Approach.** If $F : \mathcal{C} \to \mathcal{D}$ is an equivalence, there exists a pseudo-inverse $G : \mathcal{D} \to \mathcal{C}$ with natural isomorphisms $\eta : GF \Rightarrow \text{Id}_\mathcal{C}$ and $\epsilon : FG \Rightarrow \text{Id}_\mathcal{D}$. We need to show:

$$|K_{\mathcal{C}}(f) - K_{\mathcal{D}}(F(f))| \leq c$$

for some constant $c$ depending only on $F$, $G$, $\eta$, $\epsilon$.

The forward direction $K_\mathcal{D}(F(f)) \leq K_\mathcal{C}(f) + c_F$ should follow from the fact that any program $p$ for $f$ can be "translated" to a program for $F(f)$ by composing with the functor $F$, and the overhead is the fixed cost of encoding $F$'s action.

The reverse direction $K_\mathcal{C}(f) \leq K_\mathcal{D}(F(f)) + c_G$ follows by applying $G$ and adjusting by the natural isomorphisms. The key technical challenge is ensuring that the natural isomorphisms do not introduce unbounded overhead — they must have bounded complexity.

This problem is well-posed and should be provable with careful bookkeeping, analogous to the classical proof of the invariance theorem using simulation of one Turing machine by another.

#### 4.1.4 Second Problem: Categorical MDL

*Problem 4.2:* Given a dataset that consists of morphisms in a category (e.g., a set of labeled graph homomorphisms), define and implement a *Categorical Minimum Description Length* (CMDL) criterion for model selection.

Specifically: given data $D = \{f_1, \ldots, f_m\}$ where each $f_i : A_i \to B_i$ is a morphism in $\mathcal{C}$, and given a family of "model categories" $\{\mathcal{M}_\theta\}_{\theta \in \Theta}$ with functors $\pi_\theta : \mathcal{M}_\theta \to \mathcal{C}$, find:

$$\theta^* = \arg\min_\theta \left[ K(\pi_\theta) + \sum_{i=1}^m K_{\mathcal{M}_\theta}(\pi_\theta^{-1}(f_i)) \right]$$

This is the two-part MDL code: the first term measures the complexity of the model (how complex is the functor from the model to the data), and the second term measures the complexity of the data given the model (how complex are the morphisms when "viewed through" the model).

**Success Criteria.**
- *Mathematical:* Prove Conjectures 4.1 and 4.2 for at least one non-trivial class of categories (e.g., the category of finite sets, the category of finite graphs, or a topos of presheaves).
- *Computational:* Implement CMDL and demonstrate that it selects structurally appropriate models on synthetic data — e.g., given graph homomorphisms generated from a known categorical structure, CMDL should recover that structure.
- *Comparison:* Show that CMDL gives different (and better) model selection than standard MDL on datasets with categorical structure.

**Estimated Difficulty and Timeline.**
- Problem 4.1 (invariance): Medium difficulty, 2–3 months. The proof strategy is clear from the classical case; the technical challenge is in the categorical details.
- Problem 4.2 (CMDL): High difficulty for theory, medium for implementation. 4–6 months for a working version.

**Dependencies.** This direction is foundational and does not depend on other directions. Directions 3, 4, and 6 depend on the conceptual framework developed here.

---

### Direction 2: Topological Free Energy

**Goal.** Extend the Free Energy Principle to incorporate topological structure, enabling agents that are sensitive not only to *how much* their model deviates from reality but to *how* — specifically, to topological mismatches between their internal model and the environment.

#### 4.2.1 Mathematical Formulation

We build on the standard FEP framework (Friston, 2010; Parr et al., 2022) and the foundations of persistent homology (Edelsbrunner & Harer, 2010; Carlsson, 2009).

**Setting.** Let $(\mathcal{Z}, d)$ be a metric space of latent states. Let $p(z, x)$ be a generative model (joint distribution over latent states $z \in \mathcal{Z}$ and observations $x$) and let $q(z)$ be an approximate posterior (the agent's beliefs about $z$ given observations).

Both $p(\cdot | x)$ and $q(\cdot)$ define probability measures on $\mathcal{Z}$. From each, we construct a family of sublevel sets:

$$Z_q^\epsilon = \{z \in \mathcal{Z} : q(z) \geq \epsilon\}, \quad Z_p^\epsilon = \{z \in \mathcal{Z} : p(z|x) \geq \epsilon\}$$

As $\epsilon$ decreases from $\max(q)$ to 0, the sublevel sets $Z_q^\epsilon$ grow from a point (the mode) to the full support. The persistent homology of this filtration captures the topological features of the distribution at all scales.

**Definition 4.4 (Persistent Homology of a Distribution).** The *persistence diagram* of $q$ is:

$$\text{PD}_k(q) = \{(b_i, d_i) : \text{$k$-dimensional feature $i$ born at level $b_i$, dies at level $d_i$}\}$$

The persistence diagram $\text{PD}_k(p(\cdot|x))$ is defined analogously for the true posterior.

**Definition 4.5 (Topological Free Energy).** The *topological free energy* is:

$$F_{\text{top}} = \underbrace{D_{\text{KL}}(q \| p(\cdot|x)) - \ln p(x)}_{\text{standard variational free energy } F} + \sum_{k=0}^{K} \lambda_k \cdot W_r^r(\text{PD}_k(q), \text{PD}_k(p(\cdot|x)))$$

where $W_r$ is the $r$-Wasserstein distance between persistence diagrams (defined via the optimal matching between points, with unmatched points matched to the diagonal):

$$W_r^r(\text{PD}, \text{PD}') = \inf_{\gamma} \sum_{(x,y) \in \gamma} \|x - y\|_\infty^r$$

where the infimum is over all matchings $\gamma$ between $\text{PD}$ and $\text{PD}'$ (including matchings to the diagonal $\{(t,t) : t \in \mathbb{R}\}$).

The stability theorem of Cohen-Steiner et al. (2007) guarantees that $W_r(\text{PD}_k(q), \text{PD}_k(p))$ is continuous with respect to perturbations of $q$ and $p$ (under appropriate metrics on the space of distributions). This is essential for optimization.

**Gradient Flow.** To minimize $F_{\text{top}}$, we need the gradient $\nabla_\phi F_{\text{top}}$ with respect to the parameters $\phi$ of $q_\phi$. The gradient of the standard free energy term is well-known. For the topological term, we use the result of Poulenard et al. (2018) and Brüel-Gabrielsson et al. (2020) that persistence diagrams are differentiable (almost everywhere) with respect to the input data, with explicit formulas for the gradient in terms of the simplicial complex.

Specifically, if $q_\phi$ is parameterized as a mixture of Gaussians (or another differentiable family), then $\text{PD}_k(q_\phi)$ is a piecewise-differentiable function of $\phi$, and the gradient of the Wasserstein distance $W_r^r(\text{PD}_k(q_\phi), \text{PD}_k(p))$ can be computed by:

1. Computing the optimal matching $\gamma^*$ between persistence diagrams (a linear assignment problem)
2. Backpropagating through the matched pairs to the parameters $\phi$ of the distribution

#### 4.2.2 Active Inference with Topological Awareness

**Definition 4.6 (Topological Expected Free Energy).** Under active inference, the agent selects an action $a$ by minimizing the expected free energy:

$$G_{\text{top}}(a) = \underbrace{\mathbb{E}_{\tilde{q}(x', z'|a)}[F_{\text{top}}(q_{a}, p)]}_{\text{expected topological free energy after action } a}$$

where $q_a$ denotes the updated beliefs after taking action $a$ and observing the resulting $x'$. Expanding:

$$G_{\text{top}}(a) = \underbrace{G(a)}_{\text{standard expected FE}} + \sum_k \lambda_k \cdot \mathbb{E}_{\tilde{q}(x'|a)}\left[W_r^r(\text{PD}_k(q_a), \text{PD}_k(p(\cdot|x')))\right]$$

The second term drives the agent to select actions that reduce *topological* mismatch — the agent will explore to determine whether the environment has features (loops, holes, disconnected components) that its model is missing.

**Example.** Consider an agent exploring a 2D environment with an obstacle (a hole in the accessible space). The standard FEP agent maps the environment by reducing prediction error about sensory observations. The topological FEP agent additionally tracks $\beta_1$ (the number of 1-dimensional holes). If its model predicts $\beta_1(q) = 0$ (no holes) but the environment has $\beta_1(p) = 1$ (one hole, the obstacle), the topological term penalizes this mismatch, and the agent is driven to explore the boundary of the obstacle until $\beta_1(q) = 1$.

#### 4.2.3 First Problem: Reduction to Standard FEP

*Problem 4.3:* Prove that $F_{\text{top}} = F$ when both $q$ and $p(\cdot|x)$ have trivial topology.

**Formal Statement.** If $q$ and $p(\cdot|x)$ are both log-concave (e.g., Gaussian), then their superlevel sets are convex, hence contractible at all scales, and $\text{PD}_k(q) = \text{PD}_k(p(\cdot|x)) = \emptyset$ for all $k \geq 1$. Consequently, $W_r^r(\text{PD}_k(q), \text{PD}_k(p(\cdot|x))) = 0$ for all $k \geq 1$, and $F_{\text{top}} = F$.

For $k = 0$ (connected components): both log-concave distributions have a single connected component at all superlevel sets, so $\text{PD}_0$ consists of a single point at $(0, \infty)$ for both, and $W_r^r = 0$.

**Subtlety:** We need to handle the $k = 0$ case carefully. The persistence diagram $\text{PD}_0$ records connected components, which for a log-concave distribution is a single component born at the maximum and persisting to $-\infty$. Matching these yields zero cost. But for multimodal distributions, $\text{PD}_0$ has multiple points, and the topological term becomes non-trivial — correctly penalizing the mismatch in the number of modes.

This problem should be straightforward but requires careful treatment of the measure-theoretic foundations (superlevel set filtrations of probability densities, which may not be simplicial complexes in general — we need to use the nerve or Čech construction).

#### 4.2.4 Second Problem: Toy Implementation

*Problem 4.4:* Implement topological free energy minimization for a 2D toy example: approximate a target distribution with non-trivial topology (e.g., a distribution supported on an annulus, with $\beta_1 = 1$) using a mixture of Gaussians, and show that the topological free energy correctly penalizes approximations that fail to capture the hole.

Specifically:
- Target $p$: uniform distribution on an annulus in $\mathbb{R}^2$ (inner radius $r_1$, outer radius $r_2$)
- Approximation family: $q_\phi = \sum_{j=1}^J \pi_j \mathcal{N}(\mu_j, \Sigma_j)$
- Standard free energy: minimized by a mixture of Gaussians filling the annulus, possibly including mass in the hole
- Topological free energy: should additionally drive the approximation to have $\beta_1(q_\phi) = 1$, i.e., to leave the hole empty

**Success Criteria.**
- *Mathematical:* Prove Conjectures on the reduction to standard FEP in the trivial case and on the continuity/differentiability of the topological free energy.
- *Computational:* Demonstrate on a toy example that topological free energy captures structural features missed by standard free energy.
- *Significance:* Show a qualitative difference in agent behavior: a topological FEP agent explores differently from a standard FEP agent in environments with non-trivial topology.

**Estimated Difficulty and Timeline.**
- Problem 4.3 (reduction): Low-medium difficulty, 1–2 months.
- Problem 4.4 (toy implementation): Medium difficulty, 2–3 months (the computational topology part is well-tooled; the integration with FEP optimization is the novelty).

**Dependencies.** Conceptually depends on Direction 1 (categorical compression provides the framework for measuring "topological complexity"). Computationally depends on Direction 5 (dynamical inference engines for efficient optimization of the free energy functional).

---

### Direction 3: Algebraic Program Synthesis

**Goal.** Make program synthesis tractable by exploiting the algebraic structure of specific domains, achieving exponential speedups over brute-force enumeration by searching in quotient algebras rather than free algebras.

#### 4.3.1 Mathematical Formulation

**Definition 4.7 (Synthesis Problem).** An *algebraic synthesis problem* is a tuple $(A, \text{ops}, \mathcal{E}, S)$ where:
- $A$ is a set of atoms (constants and variables)
- $\text{ops} = \{\sigma_1 : A^{a_1} \to A, \ldots, \sigma_k : A^{a_k} \to A\}$ is a set of operations with specified arities $a_i$
- $\mathcal{E}$ is a set of equations (algebraic identities) over terms built from $A$ and $\text{ops}$
- $S = \{(x_1, y_1), \ldots, (x_m, y_m)\}$ is a set of input-output examples

The *solution* is a term $t \in \text{Free}(A, \text{ops})$ such that $\llbracket t \rrbracket(x_i) = y_i$ for all $i$, where $\llbracket \cdot \rrbracket$ denotes evaluation.

**Definition 4.8 (Quotient Synthesis).** The *quotient synthesis problem* replaces the search space $\text{Free}(A, \text{ops})$ with $\text{Quot}(A, \text{ops}, \mathcal{E}) = \text{Free}(A, \text{ops}) / \equiv_\mathcal{E}$, where $\equiv_\mathcal{E}$ is the congruence generated by $\mathcal{E}$. The solution is an equivalence class $[t]$ such that $\llbracket t \rrbracket(x_i) = y_i$ for all $i$.

**Algorithm: Algebraic Levin Search.** We propose a modified Levin search that exploits the quotient structure:

1. Enumerate equivalence classes $[t_1], [t_2], \ldots$ of $\text{Quot}(A, \text{ops}, \mathcal{E})$ in order of increasing size (size of the canonical representative).
2. For each class, evaluate the canonical representative on the inputs $x_1, \ldots, x_m$.
3. Return the first class that matches all outputs.

The enumeration of equivalence classes is the key step. We use the *completion* approach: given $\mathcal{E}$, compute a convergent term rewriting system $\mathcal{R}$ (using the Knuth-Bendix algorithm or its extensions) such that every term has a unique normal form under $\mathcal{R}$. Then the equivalence classes are in bijection with normal forms, and we enumerate only normal forms.

**Theorem 4.1 (Speedup Theorem, Informal).** Let $T_{\text{free}}(n, d)$ be the number of terms in $\text{Free}(A, \text{ops})$ of depth $\leq d$ over $n$ atoms, and let $T_{\text{quot}}(n, d)$ be the number of $\mathcal{R}$-normal forms of depth $\leq d$. Then:

$$\frac{T_{\text{free}}(n, d)}{T_{\text{quot}}(n, d)} \geq c^d$$

for some constant $c > 1$ depending on $\text{ops}$ and $\mathcal{E}$, provided that $\mathcal{E}$ includes at least one non-trivial identity (e.g., commutativity of a binary operation).

**Proof sketch for arithmetic.** Consider $\text{ops} = \{+, \times\}$ over $n$ variables and constants. The number of binary trees of depth $d$ is $T_{\text{free}}(n, d) = \Theta(n \cdot (2n + 2)^{2^d - 1})$ (each internal node chooses an operation, each leaf chooses an atom). Under commutativity and associativity, each equivalence class of $+$-terms corresponds to a multiset (not an ordered tree) of operands, and each $\times$-class similarly. The number of multisets of size $k$ from $n$ elements is $\binom{n+k-1}{k}$, which is polynomial in $n$ for fixed $k$, while the number of ordered trees of size $k$ is exponential. The quotient thus provides an exponential (in depth) reduction. A precise analysis requires tracking the interaction between $+$ and $\times$ via distributivity, which adds complexity but does not change the exponential character of the speedup.

#### 4.3.2 First Problem: Exponential Speedup for Arithmetic

*Problem 4.5:* For the domain of polynomial arithmetic (operations $\{+, \times\}$ over $n$ variables, identities: commutativity, associativity, and distributivity), compute the exact ratio $R(n, d) = T_{\text{free}}(n, d) / T_{\text{quot}}(n, d)$ and prove $R(n, d) = \Omega(c^d)$ for some $c > 1$.

**Approach.** The normal forms under commutativity, associativity, and distributivity of $\{+, \times\}$ are multivariate polynomials in canonical form (sorted monomials, sorted variables within each monomial). The number of such polynomials of "depth $\leq d$" (where depth measures the nesting of $+$ and $\times$ in the original term) corresponds roughly to the number of polynomials of degree $\leq 2^d$ in $n$ variables, which is $\binom{n + 2^d}{2^d}$.

The number of unquotiented terms of depth $\leq d$ is exponential in $2^d$ (double exponential in $d$), while the number of canonical forms is exponential in $d \cdot \log n$ (singly exponential). The ratio is thus at least $2^{2^d / \text{poly}(d, n)}$, which is more than exponential in $d$. This must be made precise.

#### 4.3.3 Second Problem: Extension to List Processing

*Problem 4.6:* Extend algebraic program synthesis to list processing, where:
- $A = \text{List}(\mathbb{Z})$
- $\text{ops} = \{\text{cons}, \text{head}, \text{tail}, \text{map}, \text{filter}, \text{fold}, \text{reverse}, \text{append}\}$
- $\mathcal{E}$ includes: associativity of append, map-map fusion ($\text{map}(f) \circ \text{map}(g) = \text{map}(f \circ g)$), filter-filter fusion, and other standard identities from the Haskell list library

Implement the quotient synthesis algorithm and benchmark against DreamCoder (Ellis et al., 2021) and standard enumerative synthesis on a standard list-processing benchmark.

**Success Criteria.**
- *Mathematical:* Prove the exponential speedup theorem (Problem 4.5) rigorously.
- *Computational:* Demonstrate that algebraic Levin search solves arithmetic synthesis problems faster than standard Levin search by a factor that grows exponentially with problem size.
- *Practical:* On list-processing benchmarks, achieve comparable or better synthesis times than DreamCoder with zero learning (no neural guidance), purely from algebraic structure.

**Estimated Difficulty and Timeline.**
- Problem 4.5 (arithmetic speedup): Medium difficulty, 2–3 months. The combinatorics are involved but the approach is well-defined.
- Problem 4.6 (list processing): High difficulty, 4–6 months. Requires implementing the Knuth-Bendix completion for the list identities and integrating it with the search algorithm.

**Dependencies.** Semi-independent. Benefits from Direction 1 (categorical compression theory provides the conceptual framework), but the concrete work can proceed in parallel.

---

### Direction 4: Sheaf-Theoretic Reasoning

**Goal.** Develop a reasoning system based on sheaf theory, in which knowledge is modeled as a sheaf on a space of contexts, reasoning is computing sections and cohomology, and inconsistencies are detected via cohomological obstructions.

#### 4.4.1 Mathematical Formulation

**Definition 4.9 (Knowledge Presheaf).** Let $(X, \tau)$ be a context space (Definition 3.7). A *knowledge presheaf* is a functor $\mathcal{K} : \text{Open}(X)^{\text{op}} \to \mathbf{Theory}$, where $\mathbf{Theory}$ is the category whose objects are first-order theories (sets of sentences closed under logical consequence) and whose morphisms are theory extensions (inclusions of axiom sets). Explicitly:

- For each open set $U \subseteq X$: $\mathcal{K}(U)$ is a first-order theory — the set of sentences known to hold in context $U$
- For each inclusion $U \subseteq V$: $\text{res}_{V,U} : \mathcal{K}(V) \to \mathcal{K}(U)$ is a theory morphism — knowledge in the broader context $V$ restricts to knowledge in the narrower context $U$. This restriction may *add* information (a sentence that is unknown in $V$ may become known in the more specific context $U$) or *remove* information (a sentence valid in $V$ might not be valid in $U$ if the contexts have different assumptions)

In practice, we will work with a *simplicial* version: the context space $X$ is a finite simplicial complex (vertices are atomic contexts, edges connect related contexts, triangles represent three-way context relationships, etc.), and the presheaf assigns a theory to each simplex.

**Definition 4.10 (Sheaf Condition for Knowledge).** The knowledge presheaf $\mathcal{K}$ is a *sheaf* if:
1. **Separation:** If $\phi \in \mathcal{K}(U)$ and $\phi \notin \mathcal{K}(V)$ for all $V$ in an open cover of $U$, then $\phi \notin \mathcal{K}(U)$. (Knowledge in a context is determined by knowledge in sub-contexts.)
2. **Gluing:** If $\phi_i \in \mathcal{K}(U_i)$ for an open cover $\{U_i\}$ of $U$, and $\text{res}_{U_i, U_i \cap U_j}(\phi_i) = \text{res}_{U_j, U_i \cap U_j}(\phi_j)$ for all $i, j$ (the local knowledge claims agree on overlaps), then there exists a unique $\phi \in \mathcal{K}(U)$ restricting to each $\phi_i$. (Locally consistent knowledge globalizes.)

**Cohomological Obstruction to Global Consistency.**

Given a *presheaf* $\mathcal{K}$ (not necessarily a sheaf) and a cover $\{U_i\}$ of $X$, define the Čech cochain complex:

$$\check{C}^0(\{U_i\}, \mathcal{K}) = \prod_i \mathcal{K}(U_i)$$
$$\check{C}^1(\{U_i\}, \mathcal{K}) = \prod_{i < j} \mathcal{K}(U_i \cap U_j)$$
$$\check{C}^2(\{U_i\}, \mathcal{K}) = \prod_{i < j < k} \mathcal{K}(U_i \cap U_j \cap U_k)$$

with coboundary $\delta^0 : \check{C}^0 \to \check{C}^1$ defined by $(\delta^0 s)_{ij} = \text{res}_{U_j, U_i \cap U_j}(s_j) - \text{res}_{U_i, U_i \cap U_j}(s_i)$ (where the "difference" is interpreted in the abelian group of sentences modulo logical equivalence, or in a suitable linearization of the theory).

Then:
- $\check{H}^0(\{U_i\}, \mathcal{K}) = \ker \delta^0 = \Gamma(X, \mathcal{K})$: the global sections, i.e., knowledge consistent across all contexts
- $\check{H}^1(\{U_i\}, \mathcal{K}) = \ker \delta^1 / \text{im} \, \delta^0$: the obstruction to gluing. $\check{H}^1 \neq 0$ means there exist local knowledge claims that are pairwise consistent on overlaps but cannot be globalized.

**Example 4.1.** Consider three contexts:
- $U_1$: "Morning" — knowledge: "The store is open"
- $U_2$: "Tuesday" — knowledge: "The store is open"
- $U_3$: "Holiday" — knowledge: "The store is closed"

Overlaps:
- $U_1 \cap U_2$ = "Tuesday morning": both say "open" — consistent
- $U_1 \cap U_3$ = "Holiday morning": $U_1$ says "open", $U_3$ says "closed" — inconsistent
- $U_2 \cap U_3$ = "Holiday Tuesday": $U_2$ says "open", $U_3$ says "closed" — inconsistent

The inconsistency on $U_1 \cap U_3$ and $U_2 \cap U_3$ contributes to $\check{H}^1 \neq 0$, signaling that the knowledge cannot be globalized.

But now consider a finer cover that adds $U_4$ = "Holiday with special hours" with knowledge: "The store is open 9am-12pm." This resolves some of the inconsistency (by refining the context), potentially reducing $\check{H}^1$. The cohomological approach automatically detects which refinements of the context space reduce inconsistency — this is the *computational* power of the framework.

#### 4.4.2 First Problem: Subsumption of Logic Programming

*Problem 4.7:* Show that Prolog-style Horn clause resolution is a special case of computing global sections of a knowledge sheaf.

**Approach.** A Prolog program $P$ defines a set of Horn clauses over a fixed set of predicates. We construct a context space $X_P$ as follows:
- For each predicate $p$ in $P$, define a basic open set $U_p = \{x \in X : \text{predicate } p \text{ is relevant in context } x\}$
- The topology is generated by finite intersections and arbitrary unions of these basic opens
- The sheaf $\mathcal{K}_P$ assigns to each basic open $U_p$ the set of clauses in $P$ whose head involves $p$

Then a query $?- q(\bar{t})$ corresponds to asking whether $q(\bar{t}) \in \Gamma(X_P, \mathcal{K}_P)$, i.e., whether $q(\bar{t})$ is a global section. SLD-resolution (Prolog's proof procedure) corresponds to a specific algorithm for computing this global section by traversal of the Čech complex.

#### 4.4.3 Second Problem: Cohomological Contradiction Detection

*Problem 4.8:* Exhibit a class of knowledge bases with contextual contradictions detectable by $\check{H}^1 \neq 0$ but not by standard resolution-based reasoning.

**Approach.** Construct a knowledge base $K$ with the following structure:
- For each pair of overlapping contexts $(U_i, U_j)$, the restrictions $\text{res}(K_i)$ and $\text{res}(K_j)$ to $U_i \cap U_j$ are individually consistent (no direct contradiction)
- The Čech cocycle condition fails: there exist triples $(U_i, U_j, U_k)$ where the "circular" restriction $U_i \to U_{ij} \to U_{ijk}$ vs. $U_i \to U_{ik} \to U_{ijk}$ gives different results

This is a *non-local* inconsistency: it cannot be detected by examining any pair of contexts but emerges from the global topology of the context space. Standard Prolog resolution, which operates locally (one clause at a time), will fail to detect it — it will either loop or produce an inconsistent derivation without flagging the structural source of the problem. Sheaf cohomology detects it automatically.

**Success Criteria.**
- *Mathematical:* Prove the subsumption theorem (Problem 4.7) and exhibit the required class of knowledge bases (Problem 4.8).
- *Computational:* Implement a sheaf-theoretic knowledge base system and demonstrate cohomological inconsistency detection on examples.
- *Comparison:* Show that the sheaf-theoretic system detects inconsistencies that Prolog, Answer Set Programming, and standard knowledge graph systems miss.

**Estimated Difficulty and Timeline.**
- Problem 4.7 (subsumption): Medium difficulty, 2–3 months. The connection between logic programming and sheaf theory is conceptually clear but technically involved.
- Problem 4.8 (contradiction detection): Medium-high difficulty, 3–4 months. Constructing the right examples and proving the detection gap requires care.

**Dependencies.** Closely related to Direction 1 (categorical compression provides the language for measuring the complexity of sheaves). Can proceed in parallel.

---

### Direction 5: Dynamical Inference Engines

**Goal.** Construct dynamical systems whose trajectories perform probabilistic inference, such that fixed points correspond to posterior marginals and the dynamics converge provably.

#### 4.5.1 Mathematical Formulation

**Setting.** Let $G = (V, E)$ be a graphical model (Bayesian network or Markov random field) with joint distribution:

$$p(x_1, \ldots, x_n) = \frac{1}{Z} \prod_{C \in \text{cliques}} \psi_C(x_C)$$

where $\psi_C$ are potential functions and $Z$ is the partition function. The inference task is to compute the marginal distributions $p(x_i)$ or the conditional distributions $p(x_i | x_{\text{obs}})$.

**Definition 4.11 (Inference ODE).** For each variable $x_i \in \mathbb{R}^{d_i}$, define the *inference dynamics*:

$$\frac{dx_i}{dt} = -\nabla_{x_i} F_i(x_i; \{x_j\}_{j \in \text{ne}(i)})$$

where $\text{ne}(i)$ denotes the neighbors of node $i$ in $G$, and $F_i$ is the *local free energy* of node $i$:

$$F_i(x_i; \{x_j\}) = -\ln p(x_i | \{x_j\}_{j \in \text{ne}(i)}) + \frac{1}{2}\|x_i\|^2 \cdot \beta^{-1}$$

The second term is a regularizer (proportional to "temperature" $\beta^{-1}$) that ensures the dynamics do not diverge. At $\beta = 1$, the fixed points of this ODE system are the modes of the marginal distributions.

More precisely, we define a *mean-field* version:

**Definition 4.12 (Mean-Field Inference ODE).** For each node $i$, maintain a mean parameter $\mu_i \in \mathbb{R}^{d_i}$ and evolve:

$$\frac{d\mu_i}{dt} = \mathbb{E}_{q_{-i}}[\nabla_{\mu_i} \ln p(x_i = \mu_i, x_{-i})] - \nabla_{\mu_i} H(q_i)$$

where $q_i$ is a distribution parameterized by $\mu_i$ (e.g., $q_i = \mathcal{N}(\mu_i, \sigma_i^2)$), $q_{-i} = \prod_{j \neq i} q_j$ is the mean-field approximation of the other variables, and $H(q_i)$ is the entropy of $q_i$.

This is the gradient flow of the mean-field variational free energy:

$$F_{\text{MF}}(\{\mu_i\}) = D_{\text{KL}}\left(\prod_i q_i \| p\right) = \sum_i \left[\mathbb{E}_{q_i}[\ln q_i] - \mathbb{E}_{\prod_j q_j}[\ln p]\right]$$

**Fixed Point Characterization.** At a fixed point $\mu^*$, the dynamics satisfy $d\mu_i/dt = 0$ for all $i$, which gives the *mean-field equations*:

$$q_i^*(x_i) \propto \exp\left(\mathbb{E}_{q_{-i}^*}[\ln p(x_i, x_{-i})]\right)$$

These are exactly the standard mean-field variational inference updates. The ODE formulation provides a continuous-time perspective that enables analysis of convergence rates, stability, and bifurcations.

#### 4.5.2 First Problem: Convergence for Tree-Structured Models

*Problem 4.9:* Prove that the mean-field inference ODE converges to the correct posterior marginals for tree-structured graphical models (where belief propagation is exact).

**Approach.** For tree-structured models, the mean-field approximation is exact (the posterior factorizes over the tree). The inference ODE should therefore converge to the true marginals. The proof strategy is:

1. Show that the mean-field free energy $F_{\text{MF}}$ is a Lyapunov function for the ODE: $dF_{\text{MF}}/dt \leq 0$ along trajectories, with equality only at fixed points.
2. For tree-structured models, show that $F_{\text{MF}}$ has a unique minimum (the true posterior), so the dynamics converge to the correct answer from any initialization.
3. Bound the convergence rate: $\|\mu(t) - \mu^*\| \leq Ce^{-\lambda t}$ for some constants $C$ and $\lambda > 0$ depending on the graph structure and potential functions.

The Lyapunov argument is standard for gradient flows; the uniqueness of the minimum for trees follows from the convexity of the Bethe free energy on trees (Yedidia et al., 2005); the convergence rate analysis requires spectral analysis of the Hessian of $F_{\text{MF}}$ at the minimum.

#### 4.5.3 Second Problem: Convergence Rate Analysis

*Problem 4.10:* Compare the convergence rate of the inference ODE to that of standard coordinate-ascent variational inference (CAVI) on loopy graphical models. Specifically:

1. Show that the continuous-time ODE converges at least as fast as CAVI (which corresponds to a discrete-time version of the ODE with step size 1).
2. Characterize the dependence of the convergence rate on the graph structure — specifically, on the spectral gap of the graph Laplacian and the strength of the potential functions.
3. Demonstrate cases where the continuous-time dynamics converge but CAVI oscillates (due to discretization instabilities).

**Conjecture 4.4.** The convergence rate of the inference ODE is $O(e^{-\lambda_2 t / \kappa})$, where $\lambda_2$ is the second-smallest eigenvalue of the graph Laplacian (Fiedler value) and $\kappa$ is the condition number of the Hessian of $F_{\text{MF}}$ at the minimum. For expander graphs, $\lambda_2 = \Omega(1)$, giving fast convergence independent of graph size.

#### 4.5.4 Extensions: Reservoir-Based Inference

A natural extension connects to Gap 4 (reservoir computing). Instead of designing the ODE explicitly, use a randomly initialized recurrent neural network (reservoir) as the dynamical system and train only a linear readout to extract the posterior marginals from the reservoir state.

This converts inference from an *optimization* problem (find parameters $\mu_i$ that minimize $F_{\text{MF}}$) to a *readout* problem (observe the reservoir dynamics and extract the answer). The advantage is that the reservoir's fixed dynamics may naturally perform the "exploration" needed for inference, without requiring gradient computation.

**Success Criteria.**
- *Mathematical:* Prove convergence for tree-structured models with explicit rate bounds (Problem 4.9). Characterize convergence on loopy models (Problem 4.10).
- *Computational:* Implement the inference ODE and demonstrate competitive performance with CAVI and loopy BP on standard benchmarks (Ising models, grid-structured MRFs).
- *Efficiency:* Show that the ODE approach, when discretized with adaptive step-size methods (e.g., Dormand-Prince), requires fewer "iterations" than CAVI on loopy models.

**Estimated Difficulty and Timeline.**
- Problem 4.9 (tree convergence): Medium difficulty, 2–3 months. The tools are standard (Lyapunov theory, convexity of Bethe free energy).
- Problem 4.10 (convergence rate): Medium-high difficulty, 3–4 months. Requires spectral analysis.

**Dependencies.** Independent of other directions. Can start immediately. Provides computational tools useful for Direction 2 (topological free energy optimization).

---

### Direction 6: Type-Theoretic Language Understanding

**Goal.** Develop a formalization of natural language understanding (NLU) as type checking in a dependent type theory, where parsing is type inference, semantic composition is application, and comprehension is proof search.

#### 4.6.1 Mathematical Formulation

We work in Martin-Löf type theory (MLTT) with dependent types (Martin-Löf, 1984), extended with a lexicon that maps natural language expressions to types and terms.

**Definition 4.13 (Linguistic Type Theory).** A *linguistic type theory* $\mathcal{L}$ consists of:

1. **Base types:**
   - $\text{Entity}$ — the type of entities (individuals, objects)
   - $\text{Event}$ — the type of events (occurrences, actions)
   - $\text{Prop}$ — the type of propositions
   - $\text{World}$ — the type of possible worlds (for intensional semantics)

2. **Type formers:**
   - $\Pi(x : A). B(x)$ — dependent function type (generalizes $A \to B$). If $B$ depends on $x$, this is a function whose output type depends on its input value.
   - $\Sigma(x : A). B(x)$ — dependent pair type (generalizes $A \times B$). An element is a pair $(a, b)$ where $a : A$ and $b : B(a)$.
   - $\text{Id}_A(a, b)$ — identity type (propositional equality between $a$ and $b$ of type $A$)

3. **Lexicon** $\mathcal{V}$: A function mapping each word $w$ in the vocabulary to a type or term:
   - **Common nouns** map to types: $\mathcal{V}(\text{"dog"}) = \text{Dog} : \text{Type}$, with $\text{Dog} : \text{Entity} \to \text{Type}$ (a *predicate* type, dependent on Entity)
   - **Proper nouns** map to terms of Entity: $\mathcal{V}(\text{"Alice"}) = \text{alice} : \text{Entity}$
   - **Intransitive verbs** map to dependent functions: $\mathcal{V}(\text{"runs"}) = \text{runs} : \Pi(x : \text{Entity}). \text{Event}$
   - **Transitive verbs** map to doubly-dependent functions: $\mathcal{V}(\text{"loves"}) = \text{loves} : \Pi(x : \text{Entity}). \Pi(y : \text{Entity}). \text{Prop}$
   - **Adjectives** map to type-level functions (predicates over types): $\mathcal{V}(\text{"big"}) = \text{big} : \Pi(A : \text{Type}). (A \to \text{Prop})$
   - **Determiners** map to quantifiers:
     - $\mathcal{V}(\text{"every"}) = \text{every} : \Pi(A : \text{Type}). \Pi(P : A \to \text{Prop}). \text{Prop}$, with $\text{every}(A, P) = \Pi(x : A). P(x)$
     - $\mathcal{V}(\text{"some"}) = \text{some} : \Pi(A : \text{Type}). \Pi(P : A \to \text{Prop}). \text{Prop}$, with $\text{some}(A, P) = \Sigma(x : A). P(x)$

**Example 4.2.** The sentence "Every dog runs" is parsed as:

$$\text{every}(\text{Dog}, \lambda d. \text{runs}(d)) : \text{Prop}$$

which reduces to:

$$\Pi(d : \text{Dog}). \text{runs}(d) : \text{Prop}$$

This is the proposition "for every dog $d$, $d$ runs" — exactly the correct logical form.

**Example 4.3.** The sentence "Some big dog loves Alice" is parsed as:

$$\text{some}(\Sigma(d : \text{Dog}). \text{big}(\text{Dog}, d), \lambda (d, \_). \text{loves}(d, \text{alice})) : \text{Prop}$$

which reduces to:

$$\Sigma(d : \text{Dog}). \text{big}(\text{Dog}, d) \times \text{loves}(d, \text{alice}) : \text{Prop}$$

This is: "there exists a dog $d$ that is big and loves Alice." The dependent types ensure that the bigness applies to $d$ qua dog (not qua arbitrary entity), and that the love relation has the correct argument structure.

**Parsing as Type Inference.** Given a sentence (a sequence of words $w_1, \ldots, w_n$), parsing corresponds to finding a well-typed term $t$ whose type is $\text{Prop}$ (or $\text{Event}$, etc.) such that $t$ is built from the lexical entries $\mathcal{V}(w_1), \ldots, \mathcal{V}(w_n)$ by application, abstraction, and the type-theoretic operations. This is a *type inference* problem: find the types of subexpressions given the types of the leaves.

**Comprehension as Proof Search.** Understanding a sentence means being able to derive its consequences. In the type-theoretic framework, a consequence of a proposition $P$ is a term of type $P$ (by the propositions-as-types correspondence). So comprehension corresponds to *proof search*: given a proposition $P : \text{Prop}$ (the meaning of the sentence), find terms of types that are logical consequences of $P$.

For example, from "Every dog runs" (type $\Pi(d : \text{Dog}). \text{runs}(d)$) and "Fido is a dog" (term $\text{fido} : \text{Dog}$), we derive "Fido runs" by applying the function to the argument: $\text{(every dog runs)}(\text{fido}) : \text{runs}(\text{fido})$. This is *modus ponens* in type-theoretic clothing.

#### 4.6.2 First Problem: Compositionality and Quantification

*Problem 4.11:* Implement a type-theoretic parser that correctly handles compositional semantics and quantifier scope ambiguity for a fragment of English including:
- Transitive and intransitive verbs
- Common and proper nouns
- Adjectives (intersective and non-intersective)
- Determiners (every, some, no, most)
- Relative clauses ("the dog that runs")
- Quantifier scope ambiguity ("Every student read some book")

For the scope ambiguity case, the sentence "Every student read some book" has two readings:
1. $\Pi(s : \text{Student}). \Sigma(b : \text{Book}). \text{read}(s, b)$ — every student read some (possibly different) book
2. $\Sigma(b : \text{Book}). \Pi(s : \text{Student}). \text{read}(s, b)$ — there is a specific book that every student read

The parser should produce *both* readings as well-typed terms, with the ambiguity reflected in the type inference process (multiple valid type assignments).

**Approach.** Use bidirectional type checking (Pierce & Turner, 2000) for the core type inference, with a non-deterministic "scope resolution" phase that generates all valid quantifier orderings. The scope resolution is constrained by syntactic islands and c-command relations, which can be encoded as typing constraints.

#### 4.6.3 Second Problem: Anaphora and Context-Dependence

*Problem 4.12:* Extend the type-theoretic framework to handle anaphoric reference and context-dependence. Specifically:

- **Pronouns:** "Alice runs. She is fast." The pronoun "she" must resolve to Alice. In the type-theoretic framework, this corresponds to a *free variable* that must be bound by the context. The context is modeled as a *telescope* of dependent types:

$$\Gamma = [\text{alice} : \text{Entity}, \_ : \text{Female}(\text{alice}), \_ : \text{runs}(\text{alice})]$$

The pronoun "she" is a projection from this context: $\text{she} = \pi_1(\Gamma) = \text{alice}$, selected by the constraint $\text{Female}(\text{she})$.

- **Definite descriptions:** "The dog barked" presupposes the existence and uniqueness of a salient dog. In type theory: $\text{the} : \Pi(A : \text{Type}). \text{isContr}(A) \to A$, where $\text{isContr}(A) = \Sigma(a : A). \Pi(b : A). \text{Id}_A(a, b)$ is the HoTT notion of contractibility (unique inhabitant).

- **Context shift:** "In France, the capital is Paris. In Germany, the capital is Berlin." The knowledge is context-dependent — exactly the setting for sheaf-theoretic reasoning (Direction 4). The integration of type theory and sheaf theory here is:

$$\text{the\_capital} : \Pi(c : \text{Country}). \text{Capital}(c)$$

where $\text{Capital}(c)$ is a dependent type whose inhabitant depends on the country. This is a *section* of a sheaf over the space of countries.

This problem connects Direction 6 with Direction 4 (sheaf-theoretic reasoning): anaphora resolution and context-dependence in language are instances of computing sections and resolving local-to-global consistency.

**Success Criteria.**
- *Mathematical:* Prove that the type-theoretic parser is sound (every well-typed parse corresponds to a valid logical form) and complete (every valid logical form is produced by some parse) for the specified fragment of English.
- *Computational:* Implement the parser and evaluate on the FraCaS test suite (Cooper et al., 1996), a standard benchmark for natural language inference.
- *Comparison:* Compare with Montague grammar (Montague, 1973) and Combinatory Categorial Grammar (Steedman, 2000) — show that the type-theoretic approach handles cases (especially scope ambiguity and anaphora) more naturally.

**Estimated Difficulty and Timeline.**
- Problem 4.11 (compositionality): Medium-high difficulty, 3–4 months. The type-theoretic foundations are well-established; the challenge is in the scope ambiguity mechanism.
- Problem 4.12 (anaphora): High difficulty, 4–6 months. Anaphora resolution is a notoriously difficult problem; the type-theoretic/sheaf-theoretic approach is novel and will require significant development.

**Dependencies.** Depends on Direction 1 (categorical framework for measuring the complexity of linguistic structures) and Direction 4 (sheaf-theoretic reasoning for context-dependence). The basic version (Problem 4.11) can proceed independently; the context-dependent version (Problem 4.12) requires Direction 4.

---

## Section 5: The Convergence Hypothesis

### 5.1 The Observation

The six research directions proposed in Section 4 are presented as distinct programs, each with its own mathematical framework, target problems, and success criteria. But a careful examination reveals that they are not independent — they share deep structural commonalities that suggest convergence toward a unified mathematical framework for intelligence.

The evidence for convergence is both historical and structural.

#### Historical Precedent: The Rosetta Stone

Baez & Stay (2010) demonstrated a remarkable correspondence between four seemingly disparate mathematical frameworks:

| **Physics** | **Topology** | **Logic** | **Computation** |
|---|---|---|---|
| Hilbert space | Manifold | Proposition | Type |
| Linear operator | Cobordism | Proof | Program |
| Tensor product | Disjoint union | Conjunction | Product type |
| Adjoint operator | Orientation reversal | Negation | Continuation |

This correspondence is not merely an analogy — it is a precise mathematical equivalence, mediated by category theory. Specifically, all four domains can be formalized as *symmetric monoidal categories*, and the correspondences are *symmetric monoidal functors* between them.

The Rosetta Stone demonstrates a general principle: when the same categorical structure appears in multiple domains, it reflects a deep mathematical unity that can be made precise. We hypothesize that the six research directions converge on a similar unity.

### 5.2 The Extended Rosetta Stone

We propose extending the Baez-Stay Rosetta Stone to include two additional columns: **Information/Compression** and **Inference/Probability**.

| **Physics** | **Topology** | **Logic** | **Computation** | **Information** | **Inference** |
|---|---|---|---|---|---|
| Hilbert space | Manifold | Proposition | Type | Message space | Hypothesis space |
| Linear operator | Cobordism | Proof | Program | Compression | Posterior update |
| Tensor product | Disjoint union | Conjunction | Product type | Joint encoding | Joint probability |
| Adjoint operator | Orientation reversal | Negation | Continuation | Decompression | Prior |
| Inner product | Intersection | Modus ponens | Evaluation | Mutual information | Bayes' rule |
| Entanglement | Non-separability | Non-constructivity | Non-termination | Incompressibility | Irreducible uncertainty |

Each entry in the "Information" column has a precise mathematical definition:

- **Message space** = the set of possible messages, equipped with a coding scheme (i.e., a measurable space with a reference measure)
- **Compression** = a morphism from a longer description to a shorter one (a code, in the information-theoretic sense)
- **Joint encoding** = the encoding of a pair of messages (corresponds to the tensor product/product type in other columns)
- **Decompression** = the inverse of compression (decoding)
- **Mutual information** = $I(X; Y) = H(X) + H(Y) - H(X, Y)$ (the "inner product" between random variables)
- **Incompressibility** = $K(x) \geq |x| - c$ (randomness, the information-theoretic analogue of entanglement/non-constructivity)

Similarly for the "Inference" column:

- **Hypothesis space** = the space of possible models/explanations, equipped with a prior
- **Posterior update** = the morphism from prior to posterior, given data (Bayesian update)
- **Joint probability** = $p(x, y)$ (the "tensor product" of the probability monad)
- **Prior** = the "inverse" of the posterior update (in the sense of Bayesian inversion: $p(z) = \int p(z|x) p(x) dx$ reverses the conditioning)
- **Bayes' rule** = $p(z|x) = p(x|z)p(z)/p(x)$ (the "evaluation" morphism: apply likelihood to prior)
- **Irreducible uncertainty** = aleatoric uncertainty that cannot be reduced by more data (the inferential analogue of randomness)

### 5.3 The Categorical Unification

The six columns of the Extended Rosetta Stone are unified by category theory. Specifically:

**Claim 5.1.** Each column corresponds to a symmetric monoidal category, and the correspondences between columns are (lax) symmetric monoidal functors:

1. **Physics:** The category $\mathbf{FdHilb}$ of finite-dimensional Hilbert spaces and linear maps
2. **Topology:** The category $\mathbf{nCob}$ of $n$-dimensional cobordisms
3. **Logic:** The category $\mathbf{Prop}$ of propositions and proofs (a cartesian closed category)
4. **Computation:** The category $\mathbf{Type}$ of types and programs (a CCC, equivalent to $\mathbf{Prop}$ by Curry-Howard)
5. **Information:** The category $\mathbf{Code}$ of coding schemes and compression maps (to be defined)
6. **Inference:** The category $\mathbf{Prob}$ of probability spaces and Markov kernels (the Kleisli category of the probability monad)

The functors between these categories are:

- $\mathbf{Prop} \simeq \mathbf{Type}$: the Curry-Howard-Lambek correspondence (well-established)
- $\mathbf{FdHilb} \to \mathbf{nCob}$: topological quantum field theory (Atiyah, 1988)
- $\mathbf{Code} \to \mathbf{Type}$: the coding-as-programming correspondence (Kolmogorov complexity = program length)
- $\mathbf{Prob} \to \mathbf{Code}$: Shannon's source coding theorem ($H(X)$ is the optimal code length)
- $\mathbf{Prob} \to \mathbf{Prop}$: the "probability-as-generalized-logic" interpretation (Cox's theorem)

The novel connections proposed in this paper are:
- $\mathbf{Code} \to \mathbf{Prop}$: categorical Kolmogorov complexity (Direction 1) — compression as a form of proof
- $\mathbf{Prob} \times \mathbf{nCob} \to \mathbf{Code}$: topological free energy (Direction 2) — topological structure as compression constraint
- $\mathbf{Code} \times \mathbf{Type} \to \mathbf{Type}$: algebraic program synthesis (Direction 3) — compression of the program space

### 5.4 The Unified Complexity Measure

We now state the central conjecture of this paper — the existence of a *unified complexity measure* that simultaneously captures all the notions of complexity appearing in the Extended Rosetta Stone.

**Definition 5.1 (Complexity Functor, Informal).** A *complexity functor* is a functor $K : \mathcal{C} \to (\mathbb{R}_{\geq 0}, \leq)$ from a symmetric monoidal category $\mathcal{C}$ to the poset of non-negative reals, satisfying:
1. **Monotonicity under morphisms:** If there exists a morphism $f : A \to B$, then $K(B) \leq K(A) + K(f)$ (complexity does not increase under structure-preserving maps, up to the cost of the map).
2. **Subadditivity under tensor product:** $K(A \otimes B) \leq K(A) + K(B) + O(1)$.
3. **Invariance under isomorphism:** If $A \cong B$, then $K(A) = K(B)$.

**Conjecture 5.1 (Unified Complexity Measure).** There exists a complexity functor $U$ on a suitable "universal" category $\mathcal{U}$ (containing the six categories of the Extended Rosetta Stone as subcategories) such that:

1. **Restriction to $\mathbf{Code}$:** $U$ reduces to Kolmogorov complexity. Specifically, for a string $x$ viewed as an object of $\mathbf{Code}$, $U(x) = K(x) + O(1)$.

2. **Restriction to $\mathbf{nCob}$:** $U$ reduces to topological complexity. Specifically, for a manifold $M$ viewed as an object of $\mathbf{nCob}$, $U(M) = \sum_k c_k \beta_k(M) + O(1)$, where $\beta_k$ are the Betti numbers and $c_k$ are dimensional weights.

3. **Restriction to $\mathbf{Prop}$:** $U$ reduces to proof complexity. Specifically, for a proposition $P$ viewed as an object of $\mathbf{Prop}$, $U(P) = \min\{|t| : t : P\} + O(1)$, i.e., the length of the shortest proof.

4. **Restriction to $\mathbf{Prob}$:** $U$ reduces to statistical surprise. Specifically, for a random variable $X$ viewed as an object of $\mathbf{Prob}$ (via its distribution), $U(X) = H(X) + O(1)$, i.e., the Shannon entropy.

Formally, if $\iota_i : \mathcal{C}_i \hookrightarrow \mathcal{U}$ are the inclusion functors of the six subcategories, then:

$$U \circ \iota_{\mathbf{Code}} \sim K_{\text{Kolmogorov}}, \quad U \circ \iota_{\mathbf{nCob}} \sim \sum c_k \beta_k, \quad U \circ \iota_{\mathbf{Prop}} \sim K_{\text{proof}}, \quad U \circ \iota_{\mathbf{Prob}} \sim H_{\text{Shannon}}$$

where $\sim$ denotes equality up to bounded additive constants and (in the topological case) choice of dimensional weights.

### 5.5 Why This Matters

If Conjecture 5.1 is true — or even approximately true — it would have profound implications for AI.

**For compression (Direction 1):** The optimal compression of an object is determined not just by its bit-level statistics (Kolmogorov complexity) but by its topological structure (Betti numbers), logical structure (proof length), and statistical structure (entropy), all simultaneously. A compression algorithm that exploits all four forms of structure would outperform one that uses only one.

**For inference (Direction 5):** The difficulty of inference about an object is measured by $U$ — objects with high unified complexity are inherently difficult to reason about, regardless of whether we use statistical, logical, or topological methods. This would explain why some problems are hard for *all* approaches and suggest that the right approach matches the dominant form of complexity.

**For language (Direction 6):** Natural language sentences have unified complexity: syntactic complexity (proof length of the parse), semantic complexity (Kolmogorov complexity of the meaning), pragmatic complexity (topological complexity of the context space), and statistical complexity (entropy of the distribution over interpretations). Understanding a sentence requires reducing all four simultaneously — this is what human comprehension does, and what current AI does not.

**For intelligence in general:** Intelligence might be precisely the ability to efficiently compute (or approximate) $U$ — to assess the unified complexity of situations, identify which form of complexity dominates, and apply the appropriate reduction strategy. This is what it means to "understand" something: to find the simplest unified description.

### 5.6 The Mathematical Path to Unification

The most promising mathematical setting for Conjecture 5.1 is *higher category theory* combined with *homotopy type theory* and *information geometry*. Specifically:

1. **Higher categories** provide the "universal" category $\mathcal{U}$. The $(\infty, 1)$-category of $(\infty, 1)$-categories (Lurie, 2009) is a natural candidate for a category that contains $\mathbf{FdHilb}$, $\mathbf{nCob}$, $\mathbf{Prop}$, $\mathbf{Type}$, $\mathbf{Code}$, and $\mathbf{Prob}$ as subcategories. The $\infty$-categorical framework also provides the homotopy-theoretic machinery needed for the topological aspects.

2. **HoTT** provides the internal language of $\mathcal{U}$. If $\mathcal{U}$ is an $\infty$-topos, then HoTT is its internal type theory (Shulman, 2019). The unified complexity measure $U$ would then be a definable function in HoTT — a type-theoretic construction that specializes to each of the classical complexity measures.

3. **Information geometry** (Amari, 2016) provides the metric structure. The space of probability distributions has a natural Riemannian metric (the Fisher information metric). The space of codes has a natural metric (Hamming distance, or more generally, distortion). The space of proofs has a natural metric (edit distance, or more abstractly, the simplicial metric on the proof complex). Information geometry unifies these metrics into a single geometric framework.

The convergence of these three mathematical programs — higher categories, HoTT, and information geometry — toward a unified complexity measure is the ultimate research target of this paper. We do not claim to have achieved it; we claim that Directions 1–6, pursued seriously, will converge on it naturally.

### 5.7 Evidence from Existing Connections

Several known results provide evidence for the converg
API Error: Claude's response exceeded the 32000 output token maximum. To configure this behavior, set the CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable.


I will continue from where the response was cut off, picking up at Section 5.7.

---

### 5.7 Evidence from Existing Connections

Several known results provide evidence for the convergence hypothesis, demonstrating that the proposed unified complexity measure is not merely speculative but is foreshadowed by concrete mathematical relationships.

**Connection 1: Kolmogorov Complexity and Shannon Entropy.** It is well-known that for computable distributions, the expected Kolmogorov complexity equals the Shannon entropy up to a bounded additive term:

$$\mathbb{E}_{X \sim p}[K(X)] = H(p) + O(1)$$

This result (Cover & Thomas, 2006, Theorem 14.2.4; Grünwald & Vitányi, 2004) establishes that the "Information" and "Inference" columns of the Extended Rosetta Stone are already connected at the level of complexity measures. Kolmogorov complexity of individual objects averages to Shannon entropy over distributions. A unified measure $U$ must reproduce this relationship.

**Connection 2: Proof Length and Kolmogorov Complexity.** Chaitin (1974) showed that the length of the shortest proof of a statement $\phi$ in a formal system $T$ is related to the Kolmogorov complexity of $\phi$ relative to $T$:

$$|\text{proof}_T(\phi)| \geq K(\phi | T) - O(1)$$

That is, proofs cannot be shorter than the information content of the statement (relative to the axioms). This connects the "Logic" and "Information" columns: proof complexity lower-bounds algorithmic complexity. A unified measure must account for this asymmetry — the information-theoretic complexity sets a floor, and the logical complexity adds structural overhead.

**Connection 3: Betti Numbers and Minimum Description Length.** Bubenik & Dłotko (2017) and subsequent work on persistent homology compression (Kerber et al., 2017) demonstrated that the persistence diagram of a point cloud can be used as a compressed representation, with the total persistence $\sum_i (d_i - b_i)$ serving as a measure of "topological information content." This connects the "Topology" and "Information" columns.

More precisely, the minimum number of bits needed to describe the topology of a space $X$ (up to homotopy equivalence) is bounded below by a function of the Betti numbers:

$$K(X \text{ mod homotopy}) \geq \sum_k \log_2 \beta_k(X) + O(k \log k)$$

since specifying the Betti numbers requires at least $\sum_k \log_2 \beta_k$ bits. The unified measure $U$ should capture the tighter relationship: the full homotopy type of $X$ (not just the Betti numbers) determines the topological contribution to complexity.

**Connection 4: The Probability Monad and the Coding Monad.** Fritz (2020) and Perrone (2024) developed the categorical theory of probability using the *probability monad* $\mathcal{P}$ on the category of measurable spaces. Independently, the *coding monad* (less well-studied) can be defined as the monad whose algebras are prefix-free coding schemes. The relationship between these monads — specifically, whether there is a monad morphism $\mathcal{P} \to \mathcal{C}$ from the probability monad to a suitably defined coding monad — would formalize Shannon's source coding theorem categorically. This morphism, if it exists, is a concrete instance of the functor $\mathbf{Prob} \to \mathbf{Code}$ in our Extended Rosetta Stone.

**Connection 5: Topological Data Analysis and Free Energy.** While no one has formulated topological free energy as we propose, there is suggestive work connecting topology and variational inference. Brüel-Gabrielsson et al. (2020) showed that topological features (persistence diagrams) can be used as differentiable loss functions for training generative models. This is precisely the computational ingredient needed for Direction 2 — the topological term in $F_{\text{top}}$ must be differentiable for gradient-based optimization, and the machinery for this already exists.

**Connection 6: Type Theory and Compression.** The Curry-Howard correspondence identifies proofs with programs and propositions with types. Under this correspondence, proof length = program length = code length. The unified measure's requirement that it simultaneously be proof complexity, Kolmogorov complexity, and logical complexity is not a coincidence — it is a reflection of the Curry-Howard-Lambek correspondence at the level of complexity measures.

### 5.8 The Shape of the Unified Framework

Based on the evidence above, we can sketch the likely shape of the unified framework, even though its full development is beyond the scope of this paper.

**The framework likely lives in the $(\infty, 1)$-topos of $\infty$-groupoids** (equivalently, the homotopy theory of spaces). This is because:

1. HoTT is the internal language of $(\infty, 1)$-topoi (Shulman, 2019), providing the logical/computational substrate
2. $\infty$-groupoids naturally encode topological spaces (via the homotopy hypothesis: $\infty$-groupoids $\simeq$ homotopy types), providing the topological substrate
3. The probability monad can be defined on $\infty$-groupoids (via higher measure theory), providing the probabilistic substrate
4. Kolmogorov complexity can be internalized via the computational category structure (Direction 1), providing the information-theoretic substrate

**The unified complexity measure $U(x)$ is likely defined as:**

$$U(x) = \inf_{\gamma : \mathbf{1} \to x} \text{length}(\gamma)$$

where $\gamma$ ranges over all "paths" from the terminal object $\mathbf{1}$ (representing "nothing" or "the trivial state") to $x$ in a suitably enriched $\infty$-category, and $\text{length}(\gamma)$ is measured with respect to an information-geometric metric.

This is a generalization of the geodesic definition of distance in Riemannian geometry: the complexity of $x$ is the length of the shortest path from "nothing" to $x$, where the "space" is the $\infty$-topos of all mathematical structures and the "metric" is an information-geometric one that accounts for logical, topological, statistical, and algorithmic aspects simultaneously.

**The forgetful functors** from the unified framework to each specialized domain correspond to "forgetting" some aspects of the structure:

- Forgetting topology (collapsing homotopy types to sets): $U$ reduces to $K$ (Kolmogorov complexity)
- Forgetting probability (taking support): $U$ reduces to $\sum c_k \beta_k$ (topological complexity)
- Forgetting computation (taking logical content): $U$ reduces to proof length
- Forgetting structure (taking distribution): $U$ reduces to $H$ (Shannon entropy)

This is the sense in which $U$ is "unified": it contains all four notions as projections, and its full value captures their interaction.

### 5.9 What Would Disprove the Convergence Hypothesis

The convergence hypothesis is a scientific hypothesis, not a theorem. It could be wrong. The following findings would provide evidence against it:

1. **Separation results:** If it could be shown that Kolmogorov complexity and topological complexity are *fundamentally incompatible* — for example, if there exist objects whose Kolmogorov complexity is low but whose topological complexity is high, and vice versa, in a way that no unified measure can capture both — this would refute the hypothesis. However, existing evidence suggests the opposite: random objects tend to have both high Kolmogorov complexity and high topological complexity (random simplicial complexes have many non-trivial homology groups).

2. **Categorical obstructions:** If the six categories of the Extended Rosetta Stone cannot be embedded in a common $(\infty, 1)$-category in a way that preserves their monoidal structure, then the categorical unification fails. This would require a specific no-go theorem — for example, showing that $\mathbf{Code}$ and $\mathbf{Prob}$ have incompatible monoidal structures.

3. **Computational barriers:** If computing $U$ is provably harder than computing any of its specializations (e.g., if $U$ is uncomputable in a stronger sense than $K$ alone), then the unified measure, while mathematically interesting, would be computationally useless. This is plausible — unification often comes at the cost of computability — but would not refute the mathematical content of the hypothesis, only its practical utility.

We regard the convergence hypothesis as the most ambitious and most important conjecture in this paper. If true, it provides the mathematical foundation for intelligence. If false, the failure modes are themselves informative — they tell us which aspects of intelligence are fundamentally irreducible to a single framework.

---

## Section 6: Roadmap and Practical Considerations

### 6.1 Computational Requirements

A central thesis of this paper is that the mathematical approaches proposed here require *less* computation than current AI paradigms, not more. This is not incidental — it is a direct consequence of the mathematical structure. When you exploit the algebraic, topological, or logical structure of a problem, you avoid the brute-force search that dominates current deep learning.

We now estimate the computational requirements for each direction.

#### Direction 1: Categorical Compression Theory

**Hardware:** A single workstation with a modern CPU and 16–64 GB of RAM.

**Computation profile:** The core work is *mathematical* — proving theorems, constructing definitions, verifying conjectures. The computational component (implementing CMDL) involves:
- Enumerating morphisms in small categories (categories with $\leq 100$ objects and $\leq 10{,}000$ morphisms are sufficient for proof-of-concept)
- Computing categorical Kolmogorov complexity by exhaustive search over program morphisms in small categories
- Comparing CMDL with standard MDL on datasets with categorical structure

For categories of moderate size, the enumeration is $O(|\text{Hom}|^2)$ for computing all compositions, and the complexity computation is $O(|\text{Prog}| \cdot |\text{Hom}|)$ for checking all programs against all morphisms. For proof-of-concept categories (say, $|\text{Hom}| = 10{,}000$ and $|\text{Prog}| = 1{,}000$), this is $10^7$ operations — trivial for a modern CPU.

**Estimated total compute:** $< 100$ CPU-hours for all experiments.

#### Direction 2: Topological Free Energy

**Hardware:** A workstation with a GPU (for persistent homology computation on larger point clouds) and 32–128 GB of RAM.

**Computation profile:** The computational bottleneck is persistent homology, which is $O(n^3)$ in the number of simplices in the worst case (via the standard matrix reduction algorithm). However:
- For the toy examples in Problem 4.4 (annulus in $\mathbb{R}^2$), $n \leq 10{,}000$ points suffice, yielding Vietoris-Rips complexes with $\leq 10^6$ simplices. Persistent homology at this scale takes seconds on a laptop.
- For larger experiments, approximate algorithms (e.g., Ripser, which exploits the Vietoris-Rips structure for speedup; Bauer, 2021) handle $n \leq 100{,}000$ points in minutes.
- The optimization loop (minimizing $F_{\text{top}}$ by gradient descent on $\phi$) requires computing the gradient of the Wasserstein distance between persistence diagrams. Using the differentiable persistence framework of Brüel-Gabrielsson et al. (2020), this adds $O(n^2)$ per gradient step.
- A typical experiment: 1000 gradient steps $\times$ $O(n^2)$ per step $\times$ $n = 10{,}000$ = $10^{11}$ operations. On a modern GPU, this is approximately 100 seconds.

**Estimated total compute:** $< 1{,}000$ GPU-hours for all experiments (including hyperparameter sweeps and ablations).

#### Direction 3: Algebraic Program Synthesis

**Hardware:** A single workstation.

**Computation profile:** The core computation is term enumeration in quotient algebras, which is:
- Knuth-Bendix completion: one-time cost per domain, typically $O(|\mathcal{E}|^3)$ in the number of equations. For the ring axioms ($|\mathcal{E}| \approx 10$), this is trivial.
- Normal form enumeration: the number of normal forms of depth $\leq d$ in $n$ variables is the quotient size $T_{\text{quot}}(n, d)$, which is the quantity we are trying to compute/bound. For arithmetic with $n \leq 10$ variables and $d \leq 5$, this is at most $\binom{10 + 32}{32} \approx 10^{10}$ — large but feasible with memoization.
- Evaluation of each candidate on $m$ examples: $O(m \cdot d)$ per candidate.

The *point* of Direction 3 is to avoid brute-force search. The computation should be dramatically less than neural program synthesis (which requires training a neural network with millions of parameters on thousands of examples).

**Estimated total compute:** $< 100$ CPU-hours for arithmetic experiments; $< 1{,}000$ CPU-hours for list processing experiments.

#### Direction 4: Sheaf-Theoretic Reasoning

**Hardware:** A single workstation.

**Computation profile:** The core computation is Čech cohomology on finite simplicial complexes:
- For a context space with $n$ vertices and $m$ simplices, the Čech complex has $O(m)$ entries in each dimension.
- Computing cohomology reduces to linear algebra: row-reducing the coboundary matrices $\delta^k$, which are $O(m) \times O(m)$ sparse matrices. Standard algorithms (Smith normal form over $\mathbb{Z}$, or Gaussian elimination over a field) run in $O(m^3)$ time but $O(m^2)$ in practice due to sparsity.
- For proof-of-concept knowledge bases with $n \leq 100$ contexts and $m \leq 1{,}000$ simplices, cohomology computation is instantaneous.
- For larger knowledge bases, efficient algorithms exist (CHomP, Perseus, etc.) that handle complexes with millions of simplices.

**Estimated total compute:** $< 10$ CPU-hours for all experiments.

#### Direction 5: Dynamical Inference Engines

**Hardware:** A workstation with a GPU (for ODE integration on large graphical models).

**Computation profile:**
- ODE integration: using an adaptive solver (e.g., Dormand-Prince / RK45), each step requires evaluating the right-hand side of the ODE, which involves computing local free energies $F_i$ for each node. For a graphical model with $n$ nodes and maximum degree $d$, each evaluation is $O(n \cdot d)$.
- Total integration time: $T / h$ steps, where $T$ is the total integration time and $h$ is the average step size. For well-conditioned problems, $T / h = O(\kappa \log(1/\epsilon))$, where $\kappa$ is the condition number and $\epsilon$ is the target accuracy.
- For Ising models on grids ($n = 10{,}000$, $d = 4$): each RHS evaluation is $O(40{,}000)$; with $\sim 1{,}000$ steps, total is $O(4 \times 10^7)$ — seconds on a CPU.
- For larger models, the ODE can be parallelized across nodes (each node's update depends only on its neighbors), making GPU acceleration straightforward.

**Estimated total compute:** $< 100$ GPU-hours for all experiments.

#### Direction 6: Type-Theoretic Language Understanding

**Hardware:** A single workstation.

**Computation profile:** The core computation is type inference and proof search:
- Type inference for the linguistic fragment is a constraint-solving problem. For sentences of length $\leq 20$ words with $\leq 5$ quantifiers, the number of scope orderings is $\leq 5! = 120$, each requiring a type-checking pass that is linear in sentence length.
- Proof search (for comprehension/inference) is the computationally expensive part. In general, proof search in dependent type theory is undecidable, but for the restricted fragment of natural language (where types correspond to first-order logic with bounded quantifier depth), it is decidable and typically efficient.
- For the FraCaS benchmark ($\sim 350$ problems): each problem requires parsing 2–3 sentences and checking an inference. With $O(1{,}000)$ operations per sentence, total is $O(10^6)$ — trivial.

**Estimated total compute:** $< 10$ CPU-hours for all experiments.

#### Summary of Computational Requirements

| Direction | Hardware | Est. Compute | Comparison to LLM Training |
|---|---|---|---|
| 1. Categorical Compression | 1 workstation | $< 100$ CPU-hrs | $10^{-6} \times$ GPT-4 |
| 2. Topological Free Energy | Workstation + GPU | $< 1{,}000$ GPU-hrs | $10^{-4} \times$ GPT-4 |
| 3. Algebraic Synthesis | 1 workstation | $< 1{,}000$ CPU-hrs | $10^{-6} \times$ GPT-4 |
| 4. Sheaf Reasoning | 1 workstation | $< 10$ CPU-hrs | $10^{-8} \times$ GPT-4 |
| 5. Dynamical Inference | Workstation + GPU | $< 100$ GPU-hrs | $10^{-5} \times$ GPT-4 |
| 6. Type-Theoretic NLU | 1 workstation | $< 10$ CPU-hrs | $10^{-8} \times$ GPT-4 |
| **Total** | | **$< 2{,}300$ mixed hrs** | **$\sim 10^{-4} \times$ GPT-4** |

The total computational budget for the entire research program is approximately $10^{-4}$ times the compute used to train a single large language model. This is not an accident — it is the mathematical consequence of exploiting structure rather than brute-forcing function approximation.

### 6.2 Sequencing and Dependencies

The six research directions have specific dependencies that determine the optimal sequencing. We represent the dependency graph as follows (arrows indicate "depends on"):

```
Direction 5: Dynamical Inference ─────────────────────────────┐
  (independent, start immediately)                            │
                                                              ▼
Direction 1: Categorical Compression ──────► Direction 2: Topological Free Energy
  (foundational, start immediately)              (depends on 1, 5)
       │                                              
       │                                              
       ▼                                              
Direction 4: Sheaf Reasoning ◄─────────────────────────────────
  (parallel to 1, closely related)                    
       │                                              
       ▼                                              
Direction 6: Type-Theoretic NLU                       
  (depends on 1, 4)                                   

Direction 3: Algebraic Synthesis
  (semi-independent, start in parallel)
```

**Detailed dependency analysis:**

**Directions 1 and 5 have no prerequisites** and should start immediately, in parallel. Direction 1 (categorical compression) provides the conceptual framework — the language of complexity functors, the categorical invariance theorem — that is needed by Directions 2, 4, and 6. Direction 5 (dynamical inference) provides the computational engine — fast inference via ODE integration — that is needed by Direction 2 (for optimizing topological free energy).

**Direction 4 (sheaf reasoning) can proceed in parallel with Direction 1** because the mathematical tools (sheaf cohomology, Čech complex) are independent of categorical compression. However, the *integration* of sheaf reasoning with the categorical framework (measuring the complexity of sheaves, using categorical MDL for sheaf model selection) requires Direction 1.

**Direction 3 (algebraic synthesis) is semi-independent.** Its core technical content (Knuth-Bendix completion, quotient enumeration) does not depend on the other directions. However, its conceptual framing as "compression in structured program spaces" benefits from Direction 1, and its extension to more complex domains may benefit from Direction 4 (sheaf-theoretic knowledge of domain structure).

**Direction 2 (topological free energy) depends on both Directions 1 and 5.** It needs the categorical framework (Direction 1) to formalize the topological complexity measure and the dynamical inference engine (Direction 5) to efficiently optimize the topological free energy functional.

**Direction 6 (type-theoretic NLU) depends on Directions 1 and 4.** The basic version (Problem 4.11, compositionality and quantification) can proceed independently, using only standard type theory. The advanced version (Problem 4.12, anaphora and context-dependence) requires the sheaf-theoretic framework from Direction 4, and the complexity-theoretic analysis of linguistic structures requires Direction 1.

### 6.3 Evaluation Criteria

We evaluate the research program along five dimensions, each addressing a different aspect of the question "Is this approach to AI fundamentally better than the current paradigm?"

#### 6.3.1 Mathematical Novelty and Depth

**Criterion:** Are we proving non-trivial theorems that advance mathematics, not just AI?

**Metrics:**
- Number of new theorems proved (target: $\geq 10$ per direction)
- Quality of theorems: Do they reveal unexpected connections between fields? Do they solve or make progress on known open problems?
- Are the results publishable in top mathematics journals (not just AI/ML venues)?

**Rationale:** If the mathematical foundations are sound, the AI applications will follow. Conversely, if the "AI results" are merely engineering tricks dressed in mathematical notation, they will not lead to fundamental advances. We insist on genuine mathematical contributions as the primary metric.

#### 6.3.2 Compression Performance

**Criterion:** Do the proposed methods achieve better compression ratios on structured data than neural baselines?

**Metrics:**
- Bits per symbol (BPS) on standard compression benchmarks, stratified by data type:
  - Structured data (graphs, databases, mathematical expressions): target $\geq 20\%$ improvement over gzip, brotli, and neural compression (Hoogeboom et al., 2019)
  - Unstructured data (natural images, raw text): no improvement expected (and that is fine — the point is not to beat neural compression on unstructured data but to demonstrate superior performance on structured data)
- Compression ratio as a function of data size: structured compression should scale *better* (not just have a better constant) because it exploits structure that grows with data size

**Rationale:** Compression is the most direct test of "understanding." If a system compresses data well, it has found a good model of the data. If it compresses structured data better than neural methods, it has found structure that neural methods missed.

#### 6.3.3 Sample Efficiency

**Criterion:** Can the proposed methods learn from fewer examples than neural baselines?

**Metrics:**
- Learning curves: plot performance (accuracy, loss, etc.) as a function of the number of training examples, compared to neural baselines (transformers, GNNs, etc.)
- Target: achieve the same performance as a neural baseline with $10\times$ to $100\times$ fewer examples on tasks with known structure (mathematical reasoning, logical inference, spatial reasoning)
- Zero-shot transfer: can a model trained on domain $A$ immediately generalize to a structurally similar domain $B$ without any examples from $B$? (This tests whether the model has captured the *structure* rather than the *statistics*.)

**Rationale:** Sample efficiency is the signature of structural knowledge. A system that knows the axioms of arithmetic does not need 10,000 examples to learn that $3 + 5 = 8$ — it can derive it from the axioms. Current neural systems lack this capability precisely because they lack structural knowledge.

#### 6.3.4 Compositionality

**Criterion:** Can the proposed methods generalize to novel combinations of known concepts?

**Metrics:**
- Performance on compositional generalization benchmarks:
  - SCAN (Lake & Baroni, 2018): mapping novel command sequences to action sequences
  - COGS (Kim & Linzen, 2020): interpreting novel syntactic structures
  - Mathematical reasoning: solving novel combinations of known operations
- Target: $\geq 95\%$ accuracy on compositional generalization, compared to $\leq 80\%$ for neural baselines on the hardest splits

**Rationale:** Compositionality — the ability to understand "purple elephant" from knowing "purple" and "elephant" separately — is the hallmark of systematic reasoning and the Achilles' heel of neural networks. If our mathematical approaches cannot achieve compositional generalization, they have failed at the most fundamental level.

#### 6.3.5 Transparency and Verifiability

**Criterion:** Is every reasoning step inspectable and verifiable?

**Metrics:**
- Can a human expert trace the system's reasoning from input to output? (Binary: yes/no)
- Can the system provide a *proof* (in the formal sense) of its conclusions? (Binary: yes/no)
- Can the system explain *why* it reached a conclusion (not just *that* it reached it)? (Evaluated by human judges)
- Can errors be localized? When the system makes a mistake, can the specific step where the error occurred be identified? (Binary: yes/no)

**Rationale:** Transparency is not optional for a mathematical approach to AI — it is a *theorem*. If the reasoning is based on type checking, proof search, sheaf cohomology, or algebraic manipulation, then every step is a formal mathematical operation that can be inspected, verified, and (if incorrect) corrected. This is a qualitative advantage over neural networks, where reasoning is distributed across billions of opaque parameters.

### 6.4 Timeline

We propose a 12-month research program, divided into four phases.

#### Phase 1: Foundations (Months 1–3)

**Direction 1 (Categorical Compression):**
- Month 1: Formalize definitions (computational category, categorical Kolmogorov complexity). Write up as a technical report.
- Month 2: Prove the invariance theorem for equivalences of categories (Problem 4.1). Submit to a category theory or theoretical computer science journal.
- Month 3: Begin CMDL implementation. Define the categorical MDL criterion and implement for small categories (finite sets, finite graphs).

**Direction 5 (Dynamical Inference):**
- Month 1: Implement the mean-field inference ODE for Gaussian graphical models. Verify convergence on tree-structured models.
- Month 2: Prove the convergence theorem (Problem 4.9). Characterize convergence rate in terms of spectral properties.
- Month 3: Benchmark against CAVI and loopy BP on standard graphical model benchmarks (Ising model, grid MRF).

**Direction 3 (Algebraic Synthesis):**
- Month 1: Implement Knuth-Bendix completion for ring axioms. Enumerate normal forms for arithmetic expressions.
- Month 2: Compute the ratio $R(n, d)$ and prove the exponential speedup theorem (Problem 4.5).
- Month 3: Benchmark algebraic Levin search against standard Levin search and neural synthesis on arithmetic synthesis problems.

#### Phase 2: Extensions (Months 3–6)

**Direction 2 (Topological Free Energy):**
- Month 4: Formalize the topological free energy functional $F_{\text{top}}$. Prove reduction to standard FEP in the trivial case (Problem 4.3).
- Month 5: Implement $F_{\text{top}}$ for 2D toy examples (annulus, torus). Demonstrate qualitative difference from standard FEP.
- Month 6: Derive active inference update equations for topological features. Implement a topological FEP agent in a simple 2D navigation environment.

**Direction 4 (Sheaf Reasoning):**
- Month 4: Formalize the knowledge sheaf construction. Implement Čech cohomology for finite simplicial knowledge bases.
- Month 5: Prove the subsumption of Prolog (Problem 4.7). Demonstrate on standard Prolog benchmarks.
- Month 6: Construct examples of contextual contradictions detected by $H^1 \neq 0$ (Problem 4.8). Compare with standard inconsistency detection methods.

**Direction 3 (Algebraic Synthesis, continued):**
- Month 4–5: Extend to list processing. Implement Knuth-Bendix completion for list identities.
- Month 6: Benchmark against DreamCoder on list synthesis benchmarks.

#### Phase 3: Integration and Convergence (Months 6–9)

**Cross-direction integration:**
- Month 7: Connect Directions 1 and 4 — define the complexity of a knowledge sheaf using categorical Kolmogorov complexity. Implement "sheaf compression" — finding the simplest sheaf consistent with a given set of local observations.
- Month 8: Connect Directions 1 and 5 — use the inference ODE as the computational engine for evaluating categorical complexity. Specifically, formulate "complexity computation as inference" — computing $K_\mathcal{C}(f)$ by running an inference ODE over the space of programs.
- Month 9: Begin developing the unified complexity measure $U$. Formalize the Extended Rosetta Stone. Attempt to prove (or disprove) specific instances of Conjecture 5.1 — e.g., that $U$ reduces to $K$ and $H$ simultaneously for finite probability spaces.

**Direction 6 (Type-Theoretic NLU):**
- Month 7: Implement the type-theoretic parser for the basic fragment (Problem 4.11).
- Month 8: Evaluate on FraCaS and compositional generalization benchmarks.
- Month 9: Begin integrating with Direction 4 — formalize context-dependence as sheaf sections.

#### Phase 4: Prototype and Validation (Months 9–12)

**Prototype systems:**
- Month 10: Build an integrated prototype combining sheaf-theoretic reasoning (Direction 4) with type-theoretic NLU (Direction 6) and algebraic synthesis (Direction 3). The prototype should take a natural language description of a mathematical problem, parse it type-theoretically, represent the domain knowledge as a sheaf, and synthesize a program to solve the problem.
- Month 11: Evaluate the prototype on:
  - Mathematical word problems (GSM8K, MATH benchmark)
  - Logical reasoning (FOLIO, LogicalDeduction from BIG-bench)
  - Compositional generalization (SCAN, COGS)
  - Compare with LLM baselines (GPT-4, Claude) on these tasks
- Month 12: Analyze results. Write up the full research paper. Identify which directions showed the most promise and which need more development.

**Decision point (Month 12):**
- Which of the six directions produced the strongest results?
- Is the convergence hypothesis supported by the cross-direction integrations?
- What are the next steps for a Year 2 research program?

### 6.5 What Success Looks Like

We define three tiers of success, from minimum viable contribution to transformative breakthrough.

#### Tier 1: Minimum Viable Contribution

**At minimum, this research program should produce:**

A collection of novel mathematical results — new theorems, new definitions, new frameworks — that demonstrate a fundamentally different approach to the computational problems underlying AI. Specifically:

1. A rigorous definition of categorical Kolmogorov complexity with a proved invariance theorem (Direction 1)
2. A formulation of topological free energy with proved reduction to standard FEP (Direction 2)
3. A proved exponential speedup for algebraic program synthesis in at least one domain (Direction 3)
4. A sheaf-theoretic knowledge representation with proved subsumption of logic programming (Direction 4)
5. A convergence theorem for dynamical inference on tree-structured models (Direction 5)
6. A type-theoretic parser covering a substantial fragment of English with proved soundness (Direction 6)

This minimum tier is achievable because each result is a well-defined mathematical problem with a clear attack strategy. Even if the broader vision fails — even if these approaches do not lead to practical AI systems — the mathematical contributions stand on their own as advances in their respective fields.

**Publication targets:** 4–6 papers in top venues (LICS, ICALP, NeurIPS, ICML, Journal of Pure and Applied Algebra, Annals of Mathematics and Artificial Intelligence).

#### Tier 2: Competitive Performance

**At the intermediate tier, the research program should demonstrate:**

Working prototype systems that match or exceed neural network performance on specific structured reasoning tasks, with orders of magnitude less compute. Specifically:

1. A categorical compression system that achieves better compression ratios than neural compressors on graph-structured data
2. An algebraic synthesis system that solves program synthesis benchmarks faster than DreamCoder with no learning
3. A sheaf-theoretic reasoning system that detects inconsistencies in knowledge bases that standard methods miss
4. A type-theoretic NLU system that achieves $\geq 95\%$ accuracy on compositional generalization benchmarks where LLMs score $\leq 80\%$
5. A dynamical inference engine that converges faster than variational inference on loopy graphical models

These results would demonstrate that mathematical structure can substitute for scale — that knowing the right mathematics is more powerful than having the most parameters. This would be a significant contribution even if the systems are limited to specific domains and cannot handle the full generality of natural language or open-ended reasoning.

**Publication targets:** 3–5 additional papers, including at least one in a top AI venue with experimental results.

#### Tier 3: The Moonshot

**At the highest tier, the research program should produce:**

A unified mathematical theory of intelligence — the "foundation" promised in the title — together with a working prototype that demonstrates qualitatively new AI capabilities.

Specifically:

1. **The Unified Complexity Measure:** A proved (or at least well-evidenced) version of Conjecture 5.1, showing that Kolmogorov complexity, topological complexity, proof complexity, and Shannon entropy are all projections of a single categorical construction.

2. **A "Mathematical Compiler":** A system that takes a mathematical domain specification (algebraic structure, topological space, logical theory) and automatically generates an inference/synthesis engine optimized for that domain. This is the practical realization of the convergence hypothesis — the unified framework generates specialized systems.

3. **Performance on Open-Ended Reasoning:** A prototype that matches LLM performance on mathematical reasoning (GSM8K, MATH) with $10^{-4}\times$ the compute, while providing formal proofs of every answer. This would demonstrate that the mathematical approach is not just theoretically superior but practically viable.

4. **A New Paradigm:** A clearly articulated alternative to the "scale is all you need" paradigm, backed by theorems and experiments, that provides a roadmap for AI development based on mathematical structure rather than brute-force computation.

This tier is ambitious — it may require more than 12 months, and it may not be achievable at all. But it is the right target. The history of science shows that foundational breakthroughs — quantum mechanics, information theory, computability theory — transform not just their immediate field but all of science. If a unified mathematical theory of intelligence exists, finding it is worth any amount of effort.

The transformer paradigm has given us systems that can mimic intelligence by memorizing vast corpora of human-generated text. This is an extraordinary engineering achievement. But it is not a theory of intelligence — it is a very large lookup table with sophisticated interpolation. The mathematics proposed in this paper aims at something deeper: understanding *why* intelligence works, *what* it computes, and *how* it can be achieved without the brute force of scale. If we succeed, the result will not merely be a better AI system. It will be a new chapter in our understanding of what it means to think.

---

*End of Sections 3–6.*