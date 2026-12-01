"""Part 2a — Chunking.

Two strategies so you can *measure* the difference in the benchmark:

  fixed    - sliding window of N characters (the naive baseline, provided)
  heading  - one chunk per markdown section, prefixed with a breadcrumb
             "Page title > H2 > H3" so a chunk still makes sense out of context (you write it)

Every chunk is a dict:
    {"id": "graph-nexus-features-pdf-export#3", "slug": ..., "title": ..., "section": ...,
     "breadcrumb": "PDF Export > Dependencies", "text": "PDF Export > Dependencies\n\nNone. ..."}
"""
from __future__ import annotations

import re

from .crawl import load_pages

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^```")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Naive baseline: cut the page body every `size` characters with `overlap`."""
    body = page["markdown"]
    out, start, i = [], 0, 0
    while start < len(body):
        text = body[start:start + size]
        out.append(_chunk(page, i, page["title"], text))
        i += 1
        start += size - overlap
    return out



def heading_chunks(page: dict, max_chars: int = 2000) -> list[dict]:
    chunks = []
    title = page["title"]
    lines = page["markdown"].splitlines()

    heading_path = []
    body = []
    in_code = False

    def flush():
        content = "\n".join(body).strip()

        # Skip empty sections
        if not content:
            return

        breadcrumb = " > ".join(
            [title] + [name for level, name in heading_path]
        )

        # Split long sections on blank lines
        paragraphs = re.split(r"\n\s*\n", content)
        current = ""

        for paragraph in paragraphs:
            candidate = (
                current + "\n\n" + paragraph
                if current else paragraph
            )

            if current and len(candidate) > max_chars:
                chunks.append(
                    _chunk(
                        page,
                        len(chunks),
                        breadcrumb,
                        breadcrumb + "\n\n" + current
                    )
                )
                current = paragraph
            else:
                current = candidate

        if current:
            chunks.append(
                _chunk(
                    page,
                    len(chunks),
                    breadcrumb,
                    breadcrumb + "\n\n" + current
                )
            )

    for line in lines:
        # Toggle code fence state
        if line.strip().startswith("```"):
            in_code = not in_code
            body.append(line)
            continue

        # Only detect headings outside code fences
        match = _HEADING.match(line) if not in_code else None

        if match:
            flush()
            body.clear()

            level = len(match.group(1))
            name = match.group(2).strip()

            # H1 is the page title
            if level == 1:
                heading_path.clear()
                continue

            # Remove headings at the same or deeper level
            while heading_path and heading_path[-1][0] >= level:
                heading_path.pop()

            heading_path.append((level, name))

        else:
            body.append(line)

    # Flush the final section
    flush()

    return chunks



def _chunk(page: dict, i: int, breadcrumb: str, text: str) -> dict:
    return {"id": f"{page['slug']}#{i}", "slug": page["slug"], "title": page["title"],
            "section": page.get("section", ""), "breadcrumb": breadcrumb, "text": text}


def build_chunks(strategy: str = "heading", pages: list[dict] | None = None) -> list[dict]:
    pages = pages if pages is not None else load_pages()
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    return [c for p in pages for c in fn(p)]


if __name__ == "__main__":
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"{strategy:8s} {len(chunks):5d} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")
    sample = [c for c in build_chunks("heading") if c["slug"].endswith("pdf-export")][:3]
    for c in sample:
        print("\n---", c["id"], "|", c["breadcrumb"], "\n", c["text"][:300])
