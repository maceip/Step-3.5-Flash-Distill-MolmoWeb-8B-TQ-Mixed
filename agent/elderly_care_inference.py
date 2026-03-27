"""
Stage 4: Inference & Execution — the "Elderly Care" Agent
Takes screenshots, asks the distilled Step-Molmo-8B what to do,
parses SAR (Thought, Action, Response), and executes via Playwright.

Supports two backends:
  - Local transformers (GPU required)
  - vLLM / llama.cpp OpenAI-compatible API (via docker-compose)
"""

import asyncio
import io
import json
import base64
from dataclasses import dataclass

import httpx
from PIL import Image
from playwright.async_api import async_playwright


@dataclass
class SAR:
    thought: str
    action: str
    response: str
    raw: str = ""

    @staticmethod
    def parse(text: str) -> "SAR":
        try:
            thought = text.split("<|thought|>")[1].split("<|action|>")[0].strip()
            action = text.split("<|action|>")[1].split("<|response|>")[0].strip()
            response = text.split("<|response|>")[1].strip()
            return SAR(thought=thought, action=action, response=response, raw=text)
        except (IndexError, AttributeError):
            return SAR(thought="", action="none", response="I'm having trouble reading this page.", raw=text)


class ElderlyCareInferenceWrapper:
    """DID Inference Layer — runs against a local or remote model endpoint."""

    def __init__(self, api_base: str = "http://127.0.0.1:8000/v1", model: str = "default"):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.client = httpx.AsyncClient(timeout=60.0)

    async def get_next_step(self, page, user_goal: str) -> SAR:
        """Capture screenshot, send to model, return parsed SAR."""
        screenshot_bytes = await page.screenshot(type="jpeg", quality=70)
        image = Image.open(io.BytesIO(screenshot_bytes))

        # Encode image as base64 for the OpenAI-compatible vision API
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        b64_image = base64.b64encode(buffered.getvalue()).decode()

        prompt = f"Task: {user_goal}\nObservation: [Image]"

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"},
                        },
                    ],
                }
            ],
            "max_tokens": 256,
            "temperature": 0.0,
        }

        resp = await self.client.post(f"{self.api_base}/chat/completions", json=payload)
        resp.raise_for_status()
        result = resp.json()
        text = result["choices"][0]["message"]["content"]
        return SAR.parse(text)

    async def execute_and_report(self, page, sar: SAR) -> str:
        """Execute the model's action and return the user-facing response."""
        print(f"  [THOUGHT] {sar.thought}")
        print(f"  [VOICE]   {sar.response}")

        if sar.action == "none":
            return sar.response

        # Safe execution — only allow known Playwright patterns
        allowed = self._validate_action(sar.action)
        if allowed:
            print(f"  [ACTION]  {sar.action}")
            await self._safe_exec(page, sar.action)
        else:
            print(f"  [BLOCKED] Unsafe action rejected: {sar.action}")

        return sar.response

    def _validate_action(self, action: str) -> bool:
        """Allowlist-based action validation."""
        safe_prefixes = ("page.click(", "page.fill(", "page.goto(", "page.press(")
        action_stripped = action.strip()
        return any(action_stripped.startswith(p) for p in safe_prefixes)

    async def _safe_exec(self, page, action: str):
        """Execute a validated Playwright action."""
        try:
            if action.startswith("page.click("):
                selector = action.split("page.click(")[1].rstrip(")")
                selector = selector.strip("'\"")
                await page.click(selector, timeout=5000)
            elif action.startswith("page.fill("):
                parts = action.split("page.fill(")[1].rstrip(")").split(",", 1)
                selector = parts[0].strip().strip("'\"")
                value = parts[1].strip().strip("'\"") if len(parts) > 1 else ""
                await page.fill(selector, value, timeout=5000)
            elif action.startswith("page.goto("):
                url = action.split("page.goto(")[1].rstrip(")").strip("'\"")
                await page.goto(url, timeout=10000)
            elif action.startswith("page.press("):
                parts = action.split("page.press(")[1].rstrip(")").split(",", 1)
                selector = parts[0].strip().strip("'\"")
                key = parts[1].strip().strip("'\"") if len(parts) > 1 else "Enter"
                await page.press(selector, key, timeout=5000)
        except Exception as e:
            print(f"  [ERROR]   Action failed: {e}")

    async def close(self):
        await self.client.aclose()


async def run_agent(url: str, goal: str, api_base: str = "http://127.0.0.1:8000/v1", max_steps: int = 15):
    """Main agent loop — run until 'Finish' or max steps reached."""
    agent = ElderlyCareInferenceWrapper(api_base=api_base)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        page = await browser.new_page()
        await page.goto(url, timeout=15000)

        for step_num in range(max_steps):
            print(f"\n--- Step {step_num + 1} ---")
            sar = await agent.get_next_step(page, goal)
            response = await agent.execute_and_report(page, sar)

            # Check for terminal states
            if sar.action == "none" and any(
                kw in sar.thought.lower() for kw in ["already logged in", "finished", "complete", "done"]
            ):
                print(f"\n[AGENT] Task complete: {response}")
                break

            await asyncio.sleep(1)  # Brief pause between steps

        await browser.close()
    await agent.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Elderly Care Browser Agent")
    parser.add_argument("--url", required=True, help="Starting URL")
    parser.add_argument("--goal", required=True, help="User's goal in plain language")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--max-steps", type=int, default=15)
    args = parser.parse_args()
    asyncio.run(run_agent(args.url, args.goal, args.api_base, args.max_steps))
