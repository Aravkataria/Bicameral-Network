"""
================================================================================
Render Figure 1: Vector Architecture Schematic (SVG -> PDF + 300-DPI PNG)
================================================================================
Converts the clean vector SVG `paper/figures/fig1_4pillars_architecture.svg`
into a borderless vector PDF and high-resolution PNG using headless Chrome.
================================================================================
"""

import os
import subprocess
import tempfile
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG_DIR = os.path.join(PROJECT_ROOT, "paper", "figures")
SVG_PATH = os.path.join(FIG_DIR, "fig1_4pillars_architecture.svg")
PDF_PATH = os.path.join(FIG_DIR, "fig1_4pillars_architecture.pdf")
PNG_PATH = os.path.join(FIG_DIR, "fig1_4pillars_architecture.png")

CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]


def find_browser() -> str:
    for p in CHROME_PATHS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Neither Chrome nor Edge found for vector SVG export.")


def render_fig1():
    browser = find_browser()
    with open(SVG_PATH, "r", encoding="utf-8") as f:
        svg_content = f.read()

    # Wrap SVG in a page-sized HTML document matching 1160x520px (12.083in x 5.417in at 96dpi)
    html_content = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page {{ size: 1160px 520px; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: 1160px; height: 520px; background: #ffffff; overflow: hidden; }}
  svg {{ display: block; width: 1160px; height: 520px; }}
</style>
</head>
<body>{svg_content}</body>
</html>
"""
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp_html:
        tmp_html.write(html_content)
        html_path = tmp_html.name

    file_url = "file:///" + html_path.replace("\\", "/")
    tmp_png = PNG_PATH + ".tmp.png"

    try:
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                f"--print-to-pdf={PDF_PATH}",
                "--no-pdf-header-footer",
                file_url,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                f"--screenshot={tmp_png}",
                "--window-size=2320,1040",
                "--force-device-scale-factor=2",
                file_url,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Ensure exact cropped 2320x1040 PNG at 300 DPI metadata via atomic replace
        tmp_out = PNG_PATH + ".out.png"
        with Image.open(tmp_png) as im:
            im_cropped = im.crop((0, 0, 2320, 1040))
            im_cropped.save(tmp_out, format="PNG", dpi=(300, 300))
        os.replace(tmp_out, PNG_PATH)
    finally:
        if os.path.exists(html_path):
            os.remove(html_path)
        if os.path.exists(tmp_png):
            os.remove(tmp_png)

    print(f"[OK] Exported vector PDF: {PDF_PATH}")
    print(f"[OK] Exported high-res PNG: {PNG_PATH}")


if __name__ == "__main__":
    render_fig1()
