"""Markdown note or report -> HTML -> PDF (headless Microsoft Edge), then count pages with pypdf.
Needs the packages markdown and pypdf (pip install markdown pypdf) and Edge at the path in EDGE.

    python build_note_pdf.py <note.md> <out.pdf> [--font 8.6] [--table 7.5]
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "pdflibs"))   # optional local folder; otherwise: pip install markdown pypdf (not in requirements.txt)
import markdown  # noqa: E402
from pypdf import PdfReader  # noqa: E402

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: A4; margin: 15mm 16mm 15mm 16mm; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: %(font)spt; line-height: 1.3; color: #111; }
h1 { font-size: %(h1)spt; margin: 2pt 0 3pt 0; }
h2 { font-size: %(h2)spt; margin: 6pt 0 2pt 0; border-bottom: 0.6pt solid #888; padding-bottom: 1pt; }
p { margin: 2pt 0 3pt 0; }
ul, ol { margin: 1pt 0 3pt 0; padding-left: 14pt; }
li { margin: 0 0 1pt 0; }
table { border-collapse: collapse; margin: 2pt 0 4pt 0; font-size: %(table)spt; width: 100%%; }
tr { page-break-inside: avoid; }
thead { display: table-header-group; }
th, td { border: 0.5pt solid #999; padding: 1pt 3pt; text-align: left; vertical-align: top; }
th { background: #eee; }
code { font-family: Consolas, "Courier New", monospace; font-size: 0.92em; }
pre { background: #f6f8fa; border: 0.5pt solid #d0d7de; padding: 4pt 6pt; margin: 3pt 0 5pt 0; white-space: pre-wrap; page-break-inside: avoid; }
pre code { font-size: 7.6pt; line-height: 1.25; }
img { max-width: 78%%; display: block; margin: 4pt auto; }
a { color: #0645ad; text-decoration: none; }
"""


def build(md_path: Path, pdf_path: Path, font: float, table: float) -> int:
    text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "sane_lists", "fenced_code"])
    css = CSS % {"font": font, "table": table, "h1": round(font * 1.55, 1), "h2": round(font * 1.2, 1)}
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>{md_path.stem}</title><style>{css}</style></head><body>{body}</body></html>"
    html_path = pdf_path.with_suffix(".html")
    # the HTML sits next to the note so relative images (e.g. the Stage 10 chart) resolve
    html_path = md_path.parent / (pdf_path.stem + ".build.html")
    html_path.write_text(html, encoding="utf-8")
    try:
        subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}",
                        html_path.resolve().as_uri()], check=True, capture_output=True, timeout=120)
    finally:
        html_path.unlink(missing_ok=True)
    return len(PdfReader(str(pdf_path)).pages)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("md")
    ap.add_argument("pdf")
    ap.add_argument("--font", type=float, default=8.6)
    ap.add_argument("--table", type=float, default=7.5)
    a = ap.parse_args()
    n = build(Path(a.md), Path(a.pdf).resolve(), a.font, a.table)
    print(f"{a.pdf}: {n} pages (font {a.font} pt, tables {a.table} pt)")
