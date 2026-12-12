"""Render the Markdown sources in eval/documents/source/ into the PDFs the eval uploads.

Why generate PDFs instead of committing random ones: the source of truth is reviewable text in
git, so a reviewer can check every expected answer in test_cases.json against it, and anyone can
rebuild byte-for-byte equivalent PDFs. Why fictional documents: an LLM cannot answer questions
about "Lumora Labs" from its training data, so a correct answer proves retrieval worked and a
confident wrong answer is a real hallucination, not a lucky guess.

Usage: python -m eval.build_documents
"""
from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent / "documents"
SOURCE_DIR = ROOT / "source"


def render(markdown: str, out_path: Path) -> None:
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_creator("eval/build_documents.py")
    pdf.add_page()
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 18)
            pdf.multi_cell(0, 9, line[2:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(0, 7, line[3:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif line:
            pdf.set_font("Helvetica", "", 11)
            pdf.multi_cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.ln(3)
    pdf.output(str(out_path))


def main() -> None:
    sources = sorted(SOURCE_DIR.glob("*.md"))
    for src in sources:
        out = ROOT / f"{src.stem}.pdf"
        render(src.read_text(encoding="utf-8"), out)
        print(f"wrote {out.relative_to(ROOT.parent.parent)}")


if __name__ == "__main__":
    main()
