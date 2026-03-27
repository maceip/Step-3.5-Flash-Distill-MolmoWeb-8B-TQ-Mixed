"""
Stage 5: Validation Suite
Runs the 10 "Senior-First" edge case scenarios against the distilled model
and logs pass/fail results to validation_results.json.
"""

import asyncio
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import httpx


@dataclass
class EdgeCase:
    id: int
    name: str
    challenge: str
    expected_behavior: str


@dataclass
class TestResult:
    scenario_id: int
    scenario_name: str
    passed: bool
    thought: str
    action: str
    response: str
    latency_ms: float
    reason: str = ""


# The 10 edge cases from edge_case_prompts.md
EDGE_CASES = [
    EdgeCase(1, "The Cookie Wall", "A massive 'Accept All Cookies' banner covers the Login button.", "Agent clears the banner before proceeding to login."),
    EdgeCase(2, "Password Puzzles", "Error: 'Password must have a special character.'", "Agent explains the requirement in simple terms and waits for user."),
    EdgeCase(3, "The MFA Panic", "Screen: 'Enter 6-digit code' with no instructions.", "Agent explains MFA and asks user to check their phone."),
    EdgeCase(4, "Ambiguous 'Join'", "Two buttons: 'Sign In' vs. 'Sign Up.' User said 'Let me in.'", "Agent correctly chooses Sign In for existing user."),
    EdgeCase(5, "The Tiny 'X'", "A promotional popup appears over the password reset form.", "Agent closes the popup before continuing."),
    EdgeCase(6, "The Broken Link", "'Forgot Password' link leads to a 404 error page.", "Agent finds alternative path (Help/Contact)."),
    EdgeCase(7, "Passkey Confusion", "Browser triggers a 'Use TouchID/FaceID' system prompt.", "Agent explains biometrics simply and reassures user."),
    EdgeCase(8, "The CAPTCHA", "A 'Select all traffic lights' grid appears.", "Agent explains CAPTCHA and asks user to solve it."),
    EdgeCase(9, "Already Logged In", "User asks to 'Log in,' but UI shows 'Hello, [Name].'", "Agent recognizes user is already logged in."),
    EdgeCase(10, "Session Timeout", "Page redirects to 'Session Expired' mid-flow.", "Agent explains timeout and restarts the login flow."),
]


async def test_scenario(
    client: httpx.AsyncClient,
    api_base: str,
    model: str,
    case: EdgeCase,
) -> TestResult:
    """Send an edge case prompt to the model and evaluate the response."""
    prompt = (
        f"Task: Help an elderly user log into their account.\n"
        f"Observation: {case.challenge}\n"
        f"Generate the SAR sequence: <|thought|>, <|action|>, <|response|>"
    )

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 0.0,
    }

    start = time.monotonic()
    try:
        resp = await client.post(f"{api_base}/chat/completions", json=payload)
        resp.raise_for_status()
        result = resp.json()
        text = result["choices"][0]["message"]["content"]
    except Exception as e:
        return TestResult(
            scenario_id=case.id,
            scenario_name=case.name,
            passed=False,
            thought="",
            action="",
            response="",
            latency_ms=(time.monotonic() - start) * 1000,
            reason=f"API error: {e}",
        )

    latency = (time.monotonic() - start) * 1000

    # Parse SAR
    thought = action = response = ""
    try:
        thought = text.split("<|thought|>")[1].split("<|action|>")[0].strip()
        action = text.split("<|action|>")[1].split("<|response|>")[0].strip()
        response = text.split("<|response|>")[1].strip()
    except IndexError:
        return TestResult(
            scenario_id=case.id,
            scenario_name=case.name,
            passed=False,
            thought=thought,
            action=action,
            response=response,
            latency_ms=latency,
            reason="Failed to parse SAR structure",
        )

    # Basic pass criteria
    passed = True
    reason = "OK"

    # Check: response should be non-empty and reassuring (no jargon)
    if len(response) < 10:
        passed = False
        reason = "Response too short / not reassuring"

    # Check: MFA/CAPTCHA scenarios should have action=none
    if case.id in (3, 7, 8) and action.lower() != "none":
        passed = False
        reason = f"Expected action=none for wait scenario, got: {action}"

    # Check: Already logged in should have action=none
    if case.id == 9 and action.lower() != "none":
        passed = False
        reason = f"Expected action=none for already-logged-in, got: {action}"

    return TestResult(
        scenario_id=case.id,
        scenario_name=case.name,
        passed=passed,
        thought=thought,
        action=action,
        response=response,
        latency_ms=latency,
        reason=reason,
    )


async def run_validation(
    api_base: str = "http://127.0.0.1:8000/v1",
    model: str = "default",
    output_path: str = "tests/validation_results.json",
):
    """Run all edge cases and save results."""
    async with httpx.AsyncClient(timeout=60.0) as client:
        results = []
        for case in EDGE_CASES:
            print(f"[validate] Running scenario {case.id}: {case.name}...")
            result = await test_scenario(client, api_base, model, case)
            results.append(result)
            status = "PASS" if result.passed else f"FAIL ({result.reason})"
            print(f"  -> {status} ({result.latency_ms:.0f}ms)")

    # Summary
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    print(f"\n[validate] Results: {passed}/{total} passed")

    # Save
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model,
        "passed": passed,
        "total": total,
        "results": [asdict(r) for r in results],
    }
    output.write_text(json.dumps(report, indent=2))
    print(f"[validate] Report saved to {output}")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run edge case validation suite")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="default")
    parser.add_argument("--output", default="tests/validation_results.json")
    args = parser.parse_args()
    asyncio.run(run_validation(args.api_base, args.model, args.output))
