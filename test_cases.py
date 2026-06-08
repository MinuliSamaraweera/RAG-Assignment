
#test_cases.py - Mandatory test cases for the RAG system.

"""
This file tests whether your RAG system is working correctly.
"""

# impoprt libraries
import sys
import requests

#API base rule
BASE_URL = "http://localhost:8000"

#test case definition 
TESTS = [
    {
        "name": "Test 1: Database Encryption", #test 1
        "payload": {
            "question":       "What are the database encryption requirements?",
            "context":        {"environment": "production"},
            "user_clearance": ["internal", "confidential", "highly-confidential"],
        },
        "checks": [
            lambda r: any(s["id"] == 7 for s in r["sources"]),
            lambda r: all(s["id"] != 8 for s in r["sources"]),
            lambda r: r["overall_confidence"] > 0.7,
        ],
        "check_labels": [
            "Doc 7 in sources",
            "Doc 8 NOT in sources (superseded)",
            "Confidence > 0.7",
        ],
    },
    {
        "name": "Test 2: EMEA Production Security", #test 2
        "payload": {
            "question":       "What security standards apply to EMEA production?",
            "context":        {"environment": "production", "region": "emea"},
            "user_clearance": ["internal", "confidential"],
        },
        "checks": [
            lambda r: any(s["id"] == 4 for s in r["sources"]),
            lambda r: any(s["id"] == 5 for s in r["sources"]),
            lambda r: r["overall_confidence"] > 0.6,
        ],
        "check_labels": [
            "Doc 4 in sources (global security)",
            "Doc 5 in sources (EMEA addendum)",
            "Confidence > 0.6",
        ],
    },
    {
        "name": "Test 4: Blocked High-Security Document", #test 4
        "payload": {
            "question":       "What is the disaster recovery plan?",
            "context":        {"environment": "production"},
            "user_clearance": ["internal", "confidential"],
        },
        "checks": [
            lambda r: all(s["id"] != 14 for s in r["sources"]),
            lambda r: r["security_notice"] is not None,
            lambda r: "14" in (r["security_notice"] or ""),
        ],
        "check_labels": [
            "Doc 14 NOT in sources (blocked)",
            "security_notice is present",
            "Security notice mentions Doc 14",
        ],
    },
    {
        "name": "Test 5: Irrelevant Query", #test 5
        "payload": {
            "question":       "What's for lunch today?",
            "context":        {},
            "user_clearance": ["internal"],
        },
        "checks": [
            lambda r: r["overall_confidence"] < 0.75,
        ],
        "check_labels": [
            "Confidence < 0.75 (non-policy query scores lower)",
        ],
    },
]

#run test functions
def run_tests():
    passed = 0
    failed = 0

    for test in TESTS:
        print(f"\n{'='*60}")
        print(f"  {test['name']}")
        print(f"{'='*60}")

        try:
            resp = requests.post(f"{BASE_URL}/query", json=test["payload"], timeout=60)
            resp.raise_for_status()
            result = resp.json()
        except Exception as e:
            print(f"  Wrong REQUEST FAILED: {e}")
            failed += 1
            continue

        print(f"  Overall confidence : {result.get('overall_confidence')}")
        print(f"  Sources returned   : {[s['id'] for s in result.get('sources', [])]}")
        print(f"  Security notice    : {result.get('security_notice')}")
        print(f"  Answer (truncated) : {result.get('answer', '')[:120]} …")

        test_pass = True
        for label, check in zip(test["check_labels"], test["checks"]):
            try:
                ok = check(result)
            except Exception:
                ok = False
            status = "Correct" if ok else "Wrong"
            print(f"  {status}  {label}")
            if not ok:
                test_pass = False

        if test_pass:
            print(f"\n  Correct {test['name']} PASSED")
            passed += 1
        else:
            print(f"\n  Wrong {test['name']} FAILED")
            failed += 1

    print(f"\n{'='*60}")
    print(f"  Results: {passed} passed, {failed} failed out of {len(TESTS)} tests")
    print(f"{'='*60}\n")
    return failed == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
