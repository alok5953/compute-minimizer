"""
Phase 5 Advanced Demo: Multi-Modal Sensor Fusion

A network of 30 sensors arranged in a figure-eight pattern monitors
temperature in a structured environment. The engine automatically:

1. Detects the topological structure (two loops)
2. Identifies inconsistent calibration knowledge
3. Discovers the exact temperature formula
4. Measures the network's symmetry
5. Denoises the sensor readings via inference
"""

import numpy as np
from bgd import StructuredProblem, StructuredReasoner


def build_sensor_fusion_problem() -> StructuredProblem:
    """Construct the figure-eight sensor fusion problem."""
    np.random.seed(42)

    # --- Sensor positions: figure-eight (two loops) ---
    n_sensors = 30
    n_half = n_sensors // 2
    radius = 1.5

    # Left loop
    theta1 = np.linspace(0, 2 * np.pi, n_half, endpoint=False)
    left_x = -radius + radius * np.cos(theta1)
    left_y = radius * np.sin(theta1)

    # Right loop
    theta2 = np.linspace(0, 2 * np.pi, n_sensors - n_half, endpoint=False)
    right_x = radius + radius * np.cos(theta2)
    right_y = radius * np.sin(theta2)

    positions = np.vstack([
        np.column_stack([left_x, left_y]),
        np.column_stack([right_x, right_y]),
    ])
    positions += 0.05 * np.random.randn(n_sensors, 2)

    # --- Temperature: T(x,y) = x^2 - y^2 (harmonic / saddle) ---
    noise_std = 0.15
    readings = np.array([
        (x**2 - y**2) + noise_std * np.random.randn()
        for x, y in positions
    ])

    # --- Calibration knowledge across 4 regions ---
    contexts = ["left_region", "right_region", "top_region", "bottom_region"]
    overlaps = [
        ("left_region", "top_region"),
        ("left_region", "bottom_region"),
        ("right_region", "top_region"),
        ("right_region", "bottom_region"),
        ("top_region", "bottom_region"),
        ("left_region", "right_region"),
    ]
    triangles = [
        ("left_region", "top_region", "bottom_region"),
        ("right_region", "top_region", "bottom_region"),
    ]
    knowledge = {
        "left_region": {
            "sensors_calibrated": True,
            "readings_reliable": True,
        },
        "right_region": {
            "sensors_calibrated": True,
            "readings_reliable": True,
        },
        "top_region": {
            "sensors_calibrated": True,
            "readings_reliable": False,  # contradiction!
        },
        "bottom_region": {
            "sensors_calibrated": True,
            "readings_reliable": True,
        },
    }

    # --- Synthesis examples for T(x,y) = x^2 - y^2 ---
    examples = [
        {"x": 0, "y": 0},   # T = 0
        {"x": 1, "y": 0},   # T = 1
        {"x": 0, "y": 1},   # T = -1
        {"x": 2, "y": 0},   # T = 4
        {"x": 0, "y": 2},   # T = -4
        {"x": 1, "y": 1},   # T = 0
        {"x": 3, "y": 0},   # T = 9
    ]

    return StructuredProblem(
        name="Multi-Modal Sensor Fusion (Figure-Eight)",
        data=positions,
        contexts=contexts,
        overlaps=overlaps,
        knowledge=knowledge,
        triangles=triangles,
        examples=examples,
        target_fn=lambda e: e["x"]**2 - e["y"]**2,
        variables=["x", "y"],
        constants=[0, 1],
        max_program_size=8,
        symmetry=f"cyclic_{n_sensors}",
        graph_spec=f"chain_{n_sensors}",
        seed=42,
        verbose=1,
    )


def main():
    print()
    print("=" * 70)
    print("  PHASE 5: STRUCTURED REASONING ENGINE")
    print("  Advanced Demo: Multi-Modal Sensor Fusion")
    print("=" * 70)
    print()
    print("SCENARIO: 30 sensors in a figure-eight pattern monitor")
    print("temperature T(x,y) = x^2 - y^2. Calibration records")
    print("across 4 regions contain a contradiction. The engine")
    print("automatically discovers all of this.")
    print()

    problem = build_sensor_fusion_problem()
    reasoner = StructuredReasoner()
    result = reasoner.analyze(problem)

    print()
    print(result.summary())

    # Verify synthesis correctness on unseen data
    if result.program and result.program["program"] is not None:
        prog = result.program["program"]
        test_cases = [{"x": 3, "y": 4}, {"x": -2, "y": 5}, {"x": 7, "y": 0}]
        target = lambda e: e["x"]**2 - e["y"]**2
        print("-" * 70)
        print("GENERALIZATION TEST (unseen data):")
        all_correct = True
        for tc in test_cases:
            predicted = prog.evaluate(tc)
            expected = target(tc)
            ok = predicted == expected
            all_correct = all_correct and ok
            print(f"  f({tc['x']}, {tc['y']}) = {predicted} "
                  f"(expected {expected}) {'OK' if ok else 'FAIL'}")
        print(f"  All correct: {all_correct}")
        print()

    # Serializable output
    print("-" * 70)
    print("SERIALIZABLE OUTPUT:")
    print("-" * 70)
    import json
    d = result.to_dict()
    print(json.dumps(d, indent=2, default=str))

    print()
    print("=" * 70)
    print("  DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
