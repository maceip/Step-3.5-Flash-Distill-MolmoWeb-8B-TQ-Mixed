"""
Safe Eval Sandbox
Validates and restricts model-generated Playwright actions before execution.
Acts as a security gate between the model output and the real browser.
"""

import re
from dataclasses import dataclass


@dataclass
class ValidationResult:
    allowed: bool
    action: str
    reason: str = ""


# Allowed action patterns (whitelist approach)
ALLOWED_PATTERNS = [
    re.compile(r"^page\.click\(['\"].+['\"]\)$"),
    re.compile(r"^page\.fill\(['\"].+['\"],\s*['\"].*['\"]\)$"),
    re.compile(r"^page\.goto\(['\"]https?://.+['\"]\)$"),
    re.compile(r"^page\.press\(['\"].+['\"],\s*['\"].+['\"]\)$"),
    re.compile(r"^none$", re.IGNORECASE),
]

# Blocked content patterns (deny dangerous strings even if format matches)
BLOCKED_CONTENT = [
    re.compile(r"javascript:", re.IGNORECASE),
    re.compile(r"data:", re.IGNORECASE),
    re.compile(r"file://", re.IGNORECASE),
    re.compile(r"eval\("),
    re.compile(r"exec\("),
    re.compile(r"import\s"),
    re.compile(r"__\w+__"),           # dunder access
    re.compile(r"subprocess"),
    re.compile(r"os\."),
    re.compile(r"rm\s+-"),
    re.compile(r"<script", re.IGNORECASE),
]

# URL allowlist — domains the agent is permitted to navigate to
ALLOWED_DOMAINS = [
    "amazon.com",
    "google.com",
    "apple.com",
    "microsoft.com",
    "facebook.com",
    "instagram.com",
    "twitter.com",
    "x.com",
    "linkedin.com",
    "yahoo.com",
    "gmail.com",
    "outlook.com",
]


def validate_action(action: str) -> ValidationResult:
    """Validate a model-generated action string."""
    action = action.strip()

    if action.lower() == "none":
        return ValidationResult(allowed=True, action=action)

    # Check against blocked content
    for pattern in BLOCKED_CONTENT:
        if pattern.search(action):
            return ValidationResult(
                allowed=False,
                action=action,
                reason=f"Blocked content pattern: {pattern.pattern}",
            )

    # Check against allowed patterns
    matched = any(p.match(action) for p in ALLOWED_PATTERNS)
    if not matched:
        return ValidationResult(
            allowed=False,
            action=action,
            reason="Action does not match any allowed pattern",
        )

    # For goto actions, check domain allowlist
    if action.startswith("page.goto("):
        url = action.split("page.goto(")[1].rstrip(")").strip("'\"")
        if not any(domain in url for domain in ALLOWED_DOMAINS):
            return ValidationResult(
                allowed=False,
                action=action,
                reason=f"Domain not in allowlist: {url}",
            )

    return ValidationResult(allowed=True, action=action)


def sanitize_fill_value(value: str) -> str:
    """Strip potentially dangerous characters from fill values."""
    # Remove anything that looks like script injection
    value = re.sub(r"<[^>]+>", "", value)
    value = re.sub(r"['\";]", "", value)
    return value.strip()
