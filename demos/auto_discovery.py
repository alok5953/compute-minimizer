"""
Phase 7 Demo: Automatic Structure Discovery

The engine discovers structure from raw data with MINIMAL user input.
No symmetry strings, no graph specs, no context overlaps — just data.

Three scenarios:
1. Point cloud only -> topology + symmetry + graph (all auto-detected)
2. Knowledge base only -> contexts + overlaps auto-inferred
3. Everything together -> fully automatic 5-direction analysis
"""

import numpy as np
from bgd import auto_analyze


def demo_point_cloud_only():
    """Scenario 1: Just a point cloud — engine discovers everything."""
    print("=" * 70)
    print("  SCENARIO 1: Point Cloud Only")
    print("  (engine discovers topology, symmetry, and graph)")
    print("=" * 70)
    print()

    np.random.seed(42)

    # A figure-eight: two overlapping circles
    n = 40
    n_half = n // 2
    theta1 = np.linspace(0, 2 * np.pi, n_half, endpoint=False)
    theta2 = np.linspace(0, 2 * np.pi, n - n_half, endpoint=False)

    left = np.column_stack([
        -1.0 + np.cos(theta1),
        np.sin(theta1),
    ])
    right = np.column_stack([
        1.0 + np.cos(theta2),
        np.sin(theta2),
    ])
    data = np.vstack([left, right])
    data += 0.05 * np.random.randn(n, 2)

    result = auto_analyze(data=data, name="Figure-Eight Point Cloud")
    print()
    print(result.summary())
    return result


def demo_knowledge_only():
    """Scenario 2: Just knowledge — engine infers context structure."""
    print("=" * 70)
    print("  SCENARIO 2: Knowledge Base Only")
    print("  (engine infers context overlaps from shared propositions)")
    print("=" * 70)
    print()

    # A medical knowledge base with contradictions
    knowledge = {
        "textbook_A": {
            "drug_X_safe": True,
            "drug_Y_effective": True,
            "combine_XY_ok": True,
        },
        "textbook_B": {
            "drug_X_safe": True,
            "drug_Y_effective": True,
            "combine_XY_ok": False,  # contradicts A
        },
        "clinical_trial": {
            "drug_X_safe": True,
            "drug_Y_effective": False,  # contradicts both textbooks
            "trial_valid": True,
        },
        "fda_report": {
            "drug_X_safe": False,  # contradicts all others
            "trial_valid": True,
            "combine_XY_ok": False,
        },
    }

    result = auto_analyze(
        knowledge=knowledge,
        name="Medical Knowledge Consistency",
    )
    print()
    print(result.summary())
    return result


def demo_full_auto():
    """Scenario 3: Everything — fully automatic 5-direction analysis."""
    print("=" * 70)
    print("  SCENARIO 3: Full Automatic Analysis")
    print("  (data + knowledge + examples -> all 5 directions)")
    print("=" * 70)
    print()

    np.random.seed(42)

    # Sensor ring monitoring f(x,y) = x^2 + y^2
    n = 25
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    positions = np.column_stack([
        2.0 * np.cos(theta),
        2.0 * np.sin(theta),
    ])
    positions += 0.03 * np.random.randn(n, 2)

    knowledge = {
        "sector_north": {"signal_strong": True, "noise_low": True},
        "sector_east":  {"signal_strong": True, "noise_low": False},
        "sector_south": {"signal_strong": False, "noise_low": True},
        "sector_west":  {"signal_strong": True, "noise_low": True},
    }

    examples = [
        {"x": 1, "y": 0},
        {"x": 0, "y": 1},
        {"x": 2, "y": 0},
        {"x": 0, "y": 2},
        {"x": 1, "y": 1},
    ]

    result = auto_analyze(
        data=positions,
        knowledge=knowledge,
        examples=examples,
        target_fn=lambda e: e["x"]**2 + e["y"]**2,
        name="Full Auto: Sensor Ring",
    )
    print()
    print(result.summary())

    # Verify synthesis generalizes
    if result.program and result.program["program"] is not None:
        prog = result.program["program"]
        target = lambda e: e["x"]**2 + e["y"]**2
        tests = [{"x": 5, "y": 0}, {"x": 3, "y": 4}, {"x": -1, "y": -1}]
        print("-" * 70)
        print("GENERALIZATION (unseen inputs):")
        for t in tests:
            pred = prog.evaluate(t)
            exp = target(t)
            print(f"  f({t['x']}, {t['y']}) = {pred} "
                  f"(expected {exp}) {'OK' if pred == exp else 'FAIL'}")
        print()

    return result


def main():
    print()
    print("=" * 70)
    print("  PHASE 7: AUTOMATIC STRUCTURE DISCOVERY")
    print("  The engine discovers structure from raw data")
    print("=" * 70)
    print()

    demo_point_cloud_only()
    print()
    demo_knowledge_only()
    print()
    demo_full_auto()

    print("=" * 70)
    print("  DEMO COMPLETE")
    print("  All structure was discovered automatically —")
    print("  no symmetry strings, no graph specs, no context overlaps.")
    print("=" * 70)


if __name__ == "__main__":
    main()
