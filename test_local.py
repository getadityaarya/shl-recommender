"""
test_local.py
-------------
Quick local validation of the agent logic and API schema.
Does NOT require a running server — tests the agent directly.

Usage:
    python test_local.py

Set GEMINI_API_KEY in your environment before running.
"""

import json
import os
import sys

# Simple schema check without starting the server
def check_response_schema(resp: dict, label: str):
    required = {"reply", "recommendations", "end_of_conversation"}
    missing = required - set(resp.keys())
    if missing:
        print(f"  [FAIL] {label}: missing keys {missing}")
        return False
    if not isinstance(resp["reply"], str) or not resp["reply"]:
        print(f"  [FAIL] {label}: reply must be non-empty string")
        return False
    if not isinstance(resp["recommendations"], list):
        print(f"  [FAIL] {label}: recommendations must be a list")
        return False
    if len(resp["recommendations"]) > 10:
        print(f"  [FAIL] {label}: recommendations exceeds 10 items")
        return False
    for rec in resp["recommendations"]:
        for field in ("name", "url", "test_type"):
            if field not in rec:
                print(f"  [FAIL] {label}: recommendation missing field '{field}'")
                return False
        if not rec["url"].startswith("https://www.shl.com"):
            print(f"  [FAIL] {label}: URL not from shl.com: {rec['url']}")
            return False
    if not isinstance(resp["end_of_conversation"], bool):
        print(f"  [FAIL] {label}: end_of_conversation must be bool")
        return False
    print(f"  [PASS] {label}")
    return True


def run_tests():
    print("=" * 60)
    print("SHL Recommender — Local Tests")
    print("=" * 60)

    if not os.environ.get("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY not set. Export it and re-run.")
        sys.exit(1)

    from agent import SHLAgent
    agent = SHLAgent()
    print("Agent initialized OK.\n")

    tests = [
        {
            "label": "T1: Vague query — should clarify, no recommendations",
            "messages": [{"role": "user", "content": "I need an assessment"}],
            "expect_recs": False,
        },
        {
            "label": "T2: Off-topic — should refuse",
            "messages": [{"role": "user", "content": "What is the salary for a Java developer?"}],
            "expect_recs": False,
        },
        {
            "label": "T3: Java developer with context — should recommend",
            "messages": [
                {"role": "user", "content": "I am hiring a Java developer who works with stakeholders"},
                {"role": "assistant", "content": "What is the seniority level?"},
                {"role": "user", "content": "Mid-level, around 4 years of experience"},
            ],
            "expect_recs": True,
        },
        {
            "label": "T4: Comparison question — should answer from catalog",
            "messages": [
                {"role": "user", "content": "What is the difference between OPQ32 and Verify Numerical Reasoning?"},
            ],
            "expect_recs": False,
        },
        {
            "label": "T5: Refinement — add personality tests",
            "messages": [
                {"role": "user", "content": "I need a cognitive test for a data analyst role"},
                {"role": "assistant", "content": "Here are some numerical reasoning assessments for analysts."},
                {"role": "user", "content": "Actually, also add a personality test to the list"},
            ],
            "expect_recs": True,
        },
        {
            "label": "T6: Job description text — should recommend",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Here is the job description: We are looking for a senior software engineer "
                        "with 5+ years of experience in Python and SQL. The candidate will design "
                        "data pipelines and work closely with product managers."
                    )
                }
            ],
            "expect_recs": True,
        },
    ]

    passed = 0
    for test in tests:
        print(f"Running: {test['label']}")
        try:
            result = agent.chat(test["messages"])
            schema_ok = check_response_schema(result, test["label"])
            if schema_ok:
                has_recs = len(result["recommendations"]) > 0
                if test["expect_recs"] and not has_recs:
                    print(f"  [WARN] Expected recommendations but got none")
                elif not test["expect_recs"] and has_recs:
                    print(f"  [WARN] Expected no recommendations but got {len(result['recommendations'])}")
                print(f"  Reply: {result['reply'][:120]}...")
                if result["recommendations"]:
                    print(f"  Recs ({len(result['recommendations'])}):")
                    for r in result["recommendations"][:3]:
                        print(f"    - {r['name']} ({r['test_type']}) → {r['url']}")
                passed += 1
        except Exception as e:
            print(f"  [ERROR] {e}")
        print()

    print(f"Results: {passed}/{len(tests)} tests passed schema checks.")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
