from pathlib import Path

from vision_agent import analyze_image


TEST_CASES = [
    {
        "image": Path("test_images/participant_left.jpg"),
        "expected_observation": "LEFT",
        "expected_decision": "REPOSITION",
        "expected_action": "Move right",
    },
    {
        "image": Path("test_images/participant.jpg"),
        "expected_observation": "CENTER",
        "expected_decision": "CONTINUE",
        "expected_action": "Position confirmed",
    },
    {
        "image": Path("test_images/participant_right.jpg"),
        "expected_observation": "RIGHT",
        "expected_decision": "REPOSITION",
        "expected_action": "Move left",
    },
        {
        "image": Path("test_images/no_face.jpg"),
        "expected_observation": "NOT DETECTED",
        "expected_decision": "REPOSITION",
        "expected_action": "Move into camera view",
    },
]


def run_evaluation():
    passed = 0
    total = len(TEST_CASES)

    print("\nNeuroViu Vision Agent Evaluation")
    print("=" * 45)

    for index, test in enumerate(TEST_CASES, start=1):

        result = analyze_image(test["image"])

        observation_correct = (
            result["observation"]
            == test["expected_observation"]
        )

        decision_correct = (
            result["decision"]
            == test["expected_decision"]
        )

        action_correct = (
            result["action"]
            == test["expected_action"]
        )

        success = (
            observation_correct
            and decision_correct
            and action_correct
        )

        if success:
            passed += 1

        print(f"\nTest {index}: {test['image'].name}")
        print(f"Observation: {result['observation']}")
        print(f"Decision:    {result['decision']}")
        print(f"Action:      {result['action']}")
        print(f"Result:      {'PASS' if success else 'FAIL'}")

    success_rate = (passed / total) * 100

    print("\n" + "=" * 45)
    print(f"Tests passed: {passed}/{total}")
    print(f"Task success rate: {success_rate:.1f}%")
    print("=" * 45)


if __name__ == "__main__":
    run_evaluation()