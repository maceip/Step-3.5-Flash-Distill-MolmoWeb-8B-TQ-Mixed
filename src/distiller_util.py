"""
Distiller Utilities
Converts messy HTML snapshots into clean semantic Markdown for the Teacher model.
"""

import re
from bs4 import BeautifulSoup, NavigableString


def html_to_semantic_markdown(html: str, max_length: int = 4096) -> str:
    """
    Turn raw page HTML into concise Markdown the Teacher model can reason over.
    Strips scripts, styles, and non-visible elements. Preserves form structure.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Remove non-visible / non-semantic elements
    for tag in soup(["script", "style", "noscript", "svg", "path", "meta", "link", "head"]):
        tag.decompose()

    lines = []
    _walk(soup, lines)

    md = "\n".join(lines).strip()
    # Collapse excessive blank lines
    md = re.sub(r"\n{3,}", "\n\n", md)

    if len(md) > max_length:
        md = md[:max_length] + "\n[...truncated]"

    return md


def _walk(element, lines: list, depth: int = 0):
    """Recursively walk the DOM and emit Markdown lines."""
    if isinstance(element, NavigableString):
        text = element.strip()
        if text:
            lines.append(text)
        return

    tag = element.name

    # Headings
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        level = int(tag[1])
        lines.append(f"\n{'#' * level} {element.get_text(strip=True)}\n")
        return

    # Links
    if tag == "a":
        href = element.get("href", "")
        text = element.get_text(strip=True)
        lines.append(f"[{text}]({href})")
        return

    # Buttons
    if tag == "button" or (tag == "input" and element.get("type") in ("submit", "button")):
        label = element.get_text(strip=True) or element.get("value", "Button")
        lines.append(f"**[Button: {label}]**")
        return

    # Form inputs
    if tag == "input":
        input_type = element.get("type", "text")
        name = element.get("name", element.get("placeholder", "field"))
        value = element.get("value", "")
        lines.append(f"- Input({input_type}): `{name}` = \"{value}\"")
        return

    if tag == "select":
        name = element.get("name", "dropdown")
        options = [opt.get_text(strip=True) for opt in element.find_all("option")]
        lines.append(f"- Dropdown: `{name}` options={options}")
        return

    if tag == "textarea":
        name = element.get("name", "textarea")
        lines.append(f"- Textarea: `{name}`")
        return

    # Labels
    if tag == "label":
        lines.append(f"Label: {element.get_text(strip=True)}")
        return

    # Images (alt text matters for visual models)
    if tag == "img":
        alt = element.get("alt", "image")
        lines.append(f"[Image: {alt}]")
        return

    # Lists
    if tag in ("ul", "ol"):
        lines.append("")
    if tag == "li":
        lines.append(f"  - {element.get_text(strip=True)}")
        return

    # Paragraphs / divs — recurse into children
    for child in element.children:
        _walk(child, lines, depth + 1)


def clean_url(url: str) -> str:
    """Strip tracking params from URLs for cleaner observations."""
    from urllib.parse import urlparse, parse_qs, urlencode, urlunparse

    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    # Keep only non-tracking params
    tracking_prefixes = ("utm_", "fbclid", "gclid", "ref_", "source", "campaign")
    clean = {k: v for k, v in params.items() if not any(k.startswith(p) for p in tracking_prefixes)}
    cleaned = parsed._replace(query=urlencode(clean, doseq=True))
    return urlunparse(cleaned)
