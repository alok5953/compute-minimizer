"""Tests for the bgd Structured Reasoning Engine."""

import numpy as np
from bgd import StructuredProblem, StructuredReasoner, UnifiedAnalysis, auto_analyze
from bgd.auto import detect_symmetry, detect_graph, detect_contexts, detect_variables


def test_auto_detection_empty():
    """No fields -> no directions."""
    p = StructuredProblem()
    assert p.applicable_directions() == []


def test_auto_detection_topology_only():
    """data -> direction 2."""
    p = StructuredProblem(data=np.random.randn(10, 2))
    assert p.applicable_directions() == [2]


def test_auto_detection_sheaf_only():
    """contexts + overlaps + knowledge -> direction 4."""
    p = StructuredProblem(
        contexts=["a", "b"],
        overlaps=[("a", "b")],
        knowledge={"a": {"p": True}, "b": {"p": False}},
    )
    assert p.applicable_directions() == [4]


def test_auto_detection_synthesis_only():
    """examples -> direction 3."""
    p = StructuredProblem(examples=[{"x": 1}])
    assert p.applicable_directions() == [3]


def test_auto_detection_category_only():
    """symmetry -> direction 1."""
    p = StructuredProblem(symmetry="cyclic_5")
    assert p.applicable_directions() == [1]


def test_auto_detection_inference_only():
    """graph_spec -> direction 5."""
    p = StructuredProblem(graph_spec="chain_10")
    assert p.applicable_directions() == [5]


def test_auto_detection_all():
    """All fields -> all 5 directions."""
    p = StructuredProblem(
        data=np.random.randn(10, 2),
        contexts=["a", "b"],
        overlaps=[("a", "b")],
        knowledge={"a": {"p": True}, "b": {"p": True}},
        examples=[{"x": 1}],
        symmetry="cyclic_5",
        graph_spec="chain_10",
    )
    assert p.applicable_directions() == [1, 2, 3, 4, 5]


def test_manual_direction_override():
    """directions field overrides auto-detection."""
    p = StructuredProblem(
        data=np.random.randn(10, 2),
        directions=[2],
    )
    assert p.applicable_directions() == [2]


def test_analyze_topology():
    """Analyze a circle should detect b1 >= 1."""
    np.random.seed(42)
    theta = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])

    p = StructuredProblem(name="circle", data=circle, verbose=0)
    result = StructuredReasoner().analyze(p)

    assert result.topology is not None
    assert result.topology["betti_1_estimate"] >= 1
    assert result.complexity["dominant"] == "topological"


def test_analyze_consistency():
    """Detect a contradiction in knowledge."""
    p = StructuredProblem(
        name="contradiction",
        contexts=["a", "b"],
        overlaps=[("a", "b")],
        knowledge={"a": {"fact": True}, "b": {"fact": False}},
        verbose=0,
    )
    result = StructuredReasoner().analyze(p)

    assert result.consistency is not None
    assert len(result.consistency["edge_inconsistencies"]) > 0


def test_analyze_consistent_knowledge():
    """No contradictions when knowledge agrees."""
    p = StructuredProblem(
        name="consistent",
        contexts=["a", "b"],
        overlaps=[("a", "b")],
        knowledge={"a": {"fact": True}, "b": {"fact": True}},
        verbose=0,
    )
    result = StructuredReasoner().analyze(p)

    assert result.consistency is not None
    assert len(result.consistency["edge_inconsistencies"]) == 0


def test_analyze_synthesis():
    """Synthesize x + x."""
    p = StructuredProblem(
        name="double",
        examples=[{"x": 0}, {"x": 1}, {"x": 2}, {"x": 3}],
        target_fn=lambda e: e["x"] + e["x"],
        variables=["x"],
        constants=[0, 1],
        max_program_size=5,
        verbose=0,
    )
    result = StructuredReasoner().analyze(p)

    assert result.program is not None
    assert result.program["program"] is not None
    prog = result.program["program"]
    assert prog.evaluate({"x": 7}) == 14


def test_analyze_category():
    """Categorical K_C for cyclic group."""
    p = StructuredProblem(name="cyclic", symmetry="cyclic_6", verbose=0)
    result = StructuredReasoner().analyze(p)

    assert result.structure is not None
    assert result.structure["kolmogorov"]["max_complexity"] == 5


def test_analyze_inference():
    """Inference on a chain model."""
    p = StructuredProblem(
        name="chain", graph_spec="chain_10", verbose=0,
    )
    result = StructuredReasoner().analyze(p)

    assert result.inference is not None
    assert result.inference["cavi_converged"]
    assert len(result.inference["marginals_cavi"]) == 10


def test_summary_output():
    """summary() returns a non-empty string."""
    p = StructuredProblem(
        name="test",
        data=np.random.randn(10, 2),
        verbose=0,
    )
    result = StructuredReasoner().analyze(p)
    s = result.summary()
    assert isinstance(s, str)
    assert "Structured Analysis" in s
    assert "TOPOLOGY" in s


def test_to_dict():
    """to_dict() returns a serializable dict."""
    import json
    p = StructuredProblem(
        name="test",
        symmetry="cyclic_4",
        verbose=0,
    )
    result = StructuredReasoner().analyze(p)
    d = result.to_dict()
    assert d["problem_name"] == "test"
    # Should be JSON-serializable
    json.dumps(d, default=str)


def test_full_pipeline():
    """Full 5-direction analysis runs without error."""
    np.random.seed(42)
    theta = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    data = np.column_stack([np.cos(theta), np.sin(theta)])

    p = StructuredProblem(
        name="full",
        data=data,
        contexts=["a", "b"],
        overlaps=[("a", "b")],
        knowledge={"a": {"p": True}, "b": {"p": True}},
        examples=[{"x": 0}, {"x": 1}, {"x": 2}],
        target_fn=lambda e: e["x"] + e["x"],
        variables=["x"],
        constants=[0, 1],
        max_program_size=5,
        symmetry="cyclic_5",
        graph_spec="chain_10",
        verbose=0,
    )
    result = StructuredReasoner().analyze(p)

    assert result.directions_run == [1, 2, 3, 4, 5]
    assert result.topology is not None
    assert result.consistency is not None
    assert result.program is not None
    assert result.structure is not None
    assert result.inference is not None
    assert result.complexity is not None
    assert result.complexity["total"] > 0


# ═══════════════════════════════════════════════════════════════════
#  Auto-detection tests
# ═══════════════════════════════════════════════════════════════════

def test_detect_symmetry_circle():
    """Circle should have rotational symmetry."""
    np.random.seed(42)
    theta = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    result = detect_symmetry(circle)
    assert result["confidence"] > 0.5
    assert result["on_manifold"]


def test_detect_symmetry_random():
    """Random blob should not have strong symmetry."""
    np.random.seed(42)
    blob = np.random.randn(20, 2)
    result = detect_symmetry(blob)
    # Random data should have low confidence or detect discrete
    assert result["confidence"] < 0.9 or result["symmetry"] == "discrete"


def test_detect_graph():
    """k-NN graph should have correct structure."""
    np.random.seed(42)
    data = np.random.randn(10, 2)
    result = detect_graph(data, k=3)
    assert result["n_nodes"] == 10
    assert result["k"] == 3
    assert len(result["graph_fields"]) == 10
    assert result["graph_couplings"].shape == (10, 10)
    assert all(len(nb) >= 3 for nb in result["graph_neighbors"])


def test_detect_contexts_overlaps():
    """Shared propositions should create overlaps."""
    knowledge = {
        "a": {"p": True, "q": True},
        "b": {"p": False, "r": True},
        "c": {"r": True, "s": True},
    }
    result = detect_contexts(knowledge)
    assert result["n_contexts"] == 3
    # a-b share "p", b-c share "r"
    assert result["n_overlaps"] == 2
    overlap_pairs = set(tuple(sorted(e)) for e in result["overlaps"])
    assert ("a", "b") in overlap_pairs
    assert ("b", "c") in overlap_pairs


def test_detect_contexts_triangle():
    """Three contexts all sharing propositions form a triangle."""
    knowledge = {
        "x": {"p": True},
        "y": {"p": False},
        "z": {"p": True},
    }
    result = detect_contexts(knowledge)
    assert result["n_overlaps"] == 3
    assert result["n_triangles"] == 1


def test_detect_variables():
    """Variable names and constants inferred from examples."""
    examples = [{"x": 1, "y": 2}, {"x": 3, "y": 0}]
    result = detect_variables(examples)
    assert result["variables"] == ["x", "y"]
    assert 0 in result["constants"]
    assert 1 in result["constants"]


def test_auto_analyze_data_only():
    """auto_analyze with just data runs topology + symmetry + graph."""
    np.random.seed(42)
    data = np.random.randn(15, 2)
    result = auto_analyze(data=data, name="data only", verbose=0)
    assert 2 in result.directions_run  # topology
    assert 1 in result.directions_run  # symmetry (auto-detected)
    assert 5 in result.directions_run  # graph (auto-detected)
    assert result.topology is not None


def test_auto_analyze_knowledge_only():
    """auto_analyze with just knowledge runs cohomology."""
    knowledge = {"a": {"p": True}, "b": {"p": False}}
    result = auto_analyze(knowledge=knowledge, name="kb only", verbose=0)
    assert 4 in result.directions_run
    assert result.consistency is not None
    assert len(result.consistency["edge_inconsistencies"]) > 0


def test_auto_analyze_full():
    """auto_analyze with everything runs all 5 directions."""
    np.random.seed(42)
    theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    data = np.column_stack([np.cos(theta), np.sin(theta)])
    result = auto_analyze(
        data=data,
        knowledge={"a": {"p": True}, "b": {"p": True}},
        examples=[{"x": 0}, {"x": 1}, {"x": 2}],
        target_fn=lambda e: e["x"] + e["x"],
        name="full auto",
        verbose=0,
    )
    assert len(result.directions_run) == 5
    assert result.program is not None
    assert result.program["program"] is not None


if __name__ == "__main__":
    import sys
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS: {test.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL: {test.__name__}: {e}")
            failed += 1
    print(f"\n{passed}/{passed + failed} tests passed")
    sys.exit(1 if failed else 0)
