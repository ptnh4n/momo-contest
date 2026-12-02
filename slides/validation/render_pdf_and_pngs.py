"""
render_pdf_and_pngs.py — Render all 10 SafePay SVGs (read-only) with inlined tabler-outline icons
into high-DPI PNG previews and a 10-page 16:9 submission-ready PDF via Playwright Chromium.
"""
from __future__ import annotations

import html
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import fitz
from playwright.sync_api import sync_playwright

PROJ_DIR = Path(r"c:\Users\Kiet\OneDrive\Documents\momo-contest\slides")
SVG_DIR = PROJ_DIR / "svg_output"
ICON_DIR = PROJ_DIR / "icons"
PNG_DIR = PROJ_DIR / "validation" / "preview_pngs"
PDF_OUT = PROJ_DIR / "exports" / "SafePay_Agent_MoMo_Contest.pdf"


def inline_icons(svg_text: str) -> str:
    """Replace <use data-icon="lib/name" x="..." y="..." width="..." height="..." fill="..."/>
    with an inline <svg> containing the icon's strokes colored by fill."""
    pattern = re.compile(r"<use\s+([^>]*data-icon=\"([^\"]+)\"[^>]*)/>")

    def repl(match: re.Match[str]) -> str:
        attrs_str = match.group(1)
        icon_ref = match.group(2)
        attrs = dict(re.findall(r'([a-zA-Z0-9_-]+)="([^"]*)"', attrs_str))
        icon_path = ICON_DIR / f"{icon_ref}.svg"
        if not icon_path.is_file():
            return match.group(0)

        icon_xml = icon_path.read_text(encoding="utf-8")
        # Extract viewBox and inner children of the icon SVG
        vb_m = re.search(r'viewBox="([^"]+)"', icon_xml)
        viewbox = vb_m.group(1) if vb_m else "0 0 24 24"
        inner = re.sub(r"^.*?<svg[^>]*>", "", icon_xml, count=1, flags=re.DOTALL)
        inner = re.sub(r"</svg>\s*$", "", inner, flags=re.DOTALL)

        color = attrs.get("fill", "#0F172A")
        # Tabler-outline uses stroke="currentColor"
        inner = inner.replace('stroke="currentColor"', f'stroke="{color}"')
        inner = inner.replace("currentColor", color)
        if 'stroke="' not in inner:
            # Wrap with stroke color if needed
            inner = f'<g stroke="{color}" fill="none">{inner}</g>'

        x = attrs.get("x", "0")
        y = attrs.get("y", "0")
        w = attrs.get("width", "24")
        h = attrs.get("height", "24")
        return f'<svg x="{x}" y="{y}" width="{w}" height="{h}" viewBox="{viewbox}" fill="none">{inner}</svg>'

    return pattern.sub(repl, svg_text)


def main() -> None:
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)

    svg_files = sorted(SVG_DIR.glob("*.svg"))
    assert len(svg_files) == 10, f"Expected 10 SVGs, got {len(svg_files)}"

    inlined_svgs: list[tuple[str, str]] = []
    for svg_path in svg_files:
        raw = svg_path.read_text(encoding="utf-8")
        # Validate well-formed XML first
        ET.fromstring(raw)
        inlined_svgs.append((svg_path.stem, inline_icons(raw)))

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=2)

        # Render individual high-res PNGs for visual inspection
        for stem, svg_markup in inlined_svgs:
            doc_html = (
                "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                "<style>html,body{margin:0;padding:0;width:1280px;height:720px;overflow:hidden;background:#000;}"
                "svg{display:block;width:1280px;height:720px;}</style></head>"
                f"<body>{svg_markup}</body></html>"
            )
            page.set_content(doc_html, wait_until="load")
            page.screenshot(path=str(PNG_DIR / f"{stem}.png"), type="png")
            print(f"[PNG] {stem}.png")

        # Render combined 10-page vector PDF
        slides_html = "\n".join(
            f'<div class="slide">{svg_markup}</div>' for _, svg_markup in inlined_svgs
        )
        pdf_html = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
            "@page { size: 1280px 720px; margin: 0; }"
            "html, body { margin: 0; padding: 0; }"
            ".slide { width: 1280px; height: 720px; page-break-after: always; overflow: hidden; }"
            ".slide:last-child { page-break-after: auto; }"
            ".slide svg { display: block; width: 1280px; height: 720px; }"
            "</style></head><body>"
            f"{slides_html}"
            "</body></html>"
        )
        page.set_content(pdf_html, wait_until="load")
        page.pdf(
            path=str(PDF_OUT),
            width="1280px",
            height="720px",
            print_background=True,
            prefer_css_page_size=True,
            margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
        )
        browser.close()

    # Verify PDF page count and dimensions
    doc = fitz.open(PDF_OUT)
    print(f"[PDF] {PDF_OUT} | pages={len(doc)}")
    for i, pg in enumerate(doc, 1):
        r = pg.rect
        print(f"  Page {i}: {r.width:.1f}x{r.height:.1f} pt (ratio {r.width/r.height:.3f})")
    assert len(doc) == 10, f"Expected 10 pages, got {len(doc)}"
    doc.close()


if __name__ == "__main__":
    main()
