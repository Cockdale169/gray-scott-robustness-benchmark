"""Build publication PDF (via headless Chromium) and editable DOCX (OOXML) from research_paper.tex.

Synchronizes `research_paper.pdf` and `research_paper.docx` directly from the
canonical `manuscript/research_paper.tex` and `literature/references.bib`
sources to eliminate content drift and guarantee 1:1 citation mapping.
"""

from __future__ import annotations

import base64
from html import escape
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Tuple
import zipfile
from xml.sax.saxutils import escape as xml_escape

THIS_DIR = Path(__file__).resolve().parent
RESEARCH_ROOT = THIS_DIR.parent
MANUSCRIPT_DIR = RESEARCH_ROOT / "manuscript"
BIB_PATH = RESEARCH_ROOT / "literature" / "references.bib"
TEX_PATH = MANUSCRIPT_DIR / "research_paper.tex"
PDF_PATH = MANUSCRIPT_DIR / "research_paper.pdf"
DOCX_PATH = MANUSCRIPT_DIR / "research_paper.docx"
HTML_PATH = MANUSCRIPT_DIR / "_manuscript_render.html"


def find_chromium_binary() -> Optional[Path]:
    """Locate a Chromium/Chrome/Edge executable portably across Linux, macOS, and Windows."""
    env_bin = os.environ.get("CHROMIUM_BIN") or os.environ.get("CHROME_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)

    for name in (
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
        "chrome",
        "msedge",
        "microsoft-edge",
    ):
        found = shutil.which(name)
        if found:
            return Path(found)

    candidates = [
        # macOS
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
        # Windows
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    for p in candidates:
        if p.is_file():
            return p

    # Fallback: Playwright browser cache (Linux/macOS/Windows)
    for pw_root in (
        Path.home() / "pw-browsers",
        Path.home() / ".cache" / "ms-playwright",
        Path.home() / "AppData" / "Local" / "ms-playwright",
        Path("/home/sandbox/pw-browsers"),
    ):
        if pw_root.is_dir():
            for exe in sorted(pw_root.glob("chromium-*/**/chrome*"), reverse=True):
                if exe.is_file() and os.access(exe, os.X_OK) and exe.name in ("chrome", "chrome.exe", "Chromium"):
                    return exe
    return None


def _clean_bib_value(val: str) -> str:
    """Clean LaTeX accents and braces from BibTeX field values."""
    s = val.strip()
    s = s.replace(r"{\"U}", "Ü").replace(r'\"{U}', "Ü").replace(r"\"U", "Ü")
    s = s.replace(r"{\^{e}}", "ê").replace(r"\^{e}", "ê")
    s = s.replace(r"{\c{c}}", "ç").replace(r"\c{c}", "ç")
    s = s.replace(r"\&", "&").replace(r"$\rightarrow$", "→")
    s = s.replace("--", "–")
    s = s.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def parse_bibtex(bib_path: Path) -> Dict[str, Dict[str, str]]:
    """Parse all entries from references.bib into a keyed dictionary using balanced-brace matching."""
    raw = bib_path.read_text(encoding="utf-8")
    entries: Dict[str, Dict[str, str]] = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", raw, re.S):
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        body = m.group(3)
        fields: Dict[str, str] = {"_type": entry_type, "_key": key}
        i = 0
        n = len(body)
        while i < n:
            fm = re.search(r"(\w+)\s*=\s*\{", body[i:])
            if not fm:
                break
            fname = fm.group(1).lower()
            val_start = i + fm.end()
            depth = 1
            j = val_start
            while j < n and depth > 0:
                if body[j] == "{":
                    depth += 1
                elif body[j] == "}":
                    depth -= 1
                j += 1
            fields[fname] = _clean_bib_value(body[val_start : j - 1])
            i = j
        entries[key] = fields
    return entries


def _parse_authors(author_str: str) -> List[Tuple[str, str]]:
    """Parse 'Last, First and Last2, First2' into list of (last, initials)."""
    out: List[Tuple[str, str]] = []
    for part in re.split(r"\s+and\s+", author_str):
        part = part.strip()
        if not part:
            continue
        if "," in part:
            last, first = [x.strip() for x in part.split(",", 1)]
        else:
            toks = part.split()
            last, first = toks[-1], " ".join(toks[:-1])
        initials_parts = []
        for tok in re.split(r"\s+", first):
            if not tok:
                continue
            if "-" in tok:
                initials_parts.append("-".join(f"{sub[0]}." for sub in tok.split("-") if sub))
            else:
                initials_parts.append(f"{tok[0]}.")
        out.append((last, " ".join(initials_parts)))
    return out


def _short_author_label(entry: Dict[str, str]) -> str:
    authors = _parse_authors(entry.get("author", ""))
    if not authors:
        return entry.get("_key", "Unknown")
    if len(authors) == 1:
        return authors[0][0]
    if len(authors) == 2:
        return f"{authors[0][0]} & {authors[1][0]}"
    return f"{authors[0][0]} et al."


def format_apa_reference(entry: Dict[str, str], for_html: bool = True) -> str:
    """Format a parsed BibTeX entry in clean APA / plainnat academic style."""
    authors = _parse_authors(entry.get("author", ""))
    if len(authors) == 1:
        auth_fmt = f"{authors[0][0]}, {authors[0][1]}"
    elif len(authors) == 2:
        auth_fmt = f"{authors[0][0]}, {authors[0][1]}, & {authors[1][0]}, {authors[1][1]}"
    else:
        auth_fmt = ", ".join(f"{l}, {i}" for l, i in authors[:-1]) + f", & {authors[-1][0]}, {authors[-1][1]}"

    year = entry.get("year", "")
    title = entry.get("title", "")
    doi = entry.get("doi", "")
    url = entry.get("url", f"https://doi.org/{doi}" if doi else "")

    if for_html:
        auth_h = escape(auth_fmt)
        title_h = escape(title)
        if entry.get("_type") == "book":
            ed = f" ({escape(entry['edition'])} ed.)" if "edition" in entry else ""
            pub = escape(entry.get("publisher", ""))
            core = f"{auth_h} ({escape(year)}). <em>{title_h}</em>{ed}. {pub}."
        else:
            journal = escape(entry.get("journal", ""))
            vol = escape(entry.get("volume", ""))
            num = f"({escape(entry['number'])})" if "number" in entry else ""
            pages = f", {escape(entry['pages'])}" if "pages" in entry else ""
            core = f"{auth_h} ({escape(year)}). {title_h}. <em>{journal}</em>, <em>{vol}</em>{num}{pages}."
        if url:
            core += f' <a href="{escape(url)}">{escape(url)}</a>'
        return core
    else:
        if entry.get("_type") == "book":
            ed = f" ({entry['edition']} ed.)" if "edition" in entry else ""
            pub = entry.get("publisher", "")
            core = f"{auth_fmt} ({year}). {title}{ed}. {pub}."
        else:
            journal = entry.get("journal", "")
            vol = entry.get("volume", "")
            num = f"({entry['number']})" if "number" in entry else ""
            pages = f", {entry['pages']}" if "pages" in entry else ""
            core = f"{auth_fmt} ({year}). {title}. {journal}, {vol}{num}{pages}."
        if url:
            core += f" {url}"
        return core


def _expand_citations(text: str, bib: Dict[str, Dict[str, str]]) -> str:
    """Resolve natbib \\citep, \\citet, and \\cite commands into author-year text."""
    def _format_keys(keys_raw: str, textual: bool, pre: str = "", post: str = "") -> str:
        keys = [k.strip() for k in keys_raw.split(",") if k.strip()]
        # Group consecutive citations by same author list (e.g., Gray & Scott, 1983, 1984)
        grouped: List[Tuple[str, List[str]]] = []
        for k in keys:
            if k not in bib:
                raise KeyError(f"Citation key '{k}' not found in {BIB_PATH}")
            lbl = _short_author_label(bib[k])
            yr = bib[k].get("year", "")
            if grouped and grouped[-1][0] == lbl:
                grouped[-1][1].append(yr)
            else:
                grouped.append((lbl, [yr]))
        if textual:
            parts = []
            for lbl, yrs in grouped:
                yr_str = ", ".join(yrs)
                if post:
                    parts.append(f"{lbl} ({yr_str}, {post})")
                else:
                    parts.append(f"{lbl} ({yr_str})")
            return "; ".join(parts)
        else:
            inner = "; ".join(f"{lbl}, {', '.join(yrs)}" for lbl, yrs in grouped)
            if pre:
                inner = f"{pre} {inner}"
            if post:
                inner = f"{inner}, {post}"
            return f"({inner})"

    # \citep[pre][post]{keys} or \citep[post]{keys} or \citep{keys}
    def _rep_citep(m: re.Match) -> str:
        opt1, opt2, keys = m.group(1), m.group(2), m.group(3)
        if opt1 is not None and opt2 is not None:
            pre, post = opt1.strip(), opt2.strip()
        elif opt1 is not None:
            pre, post = "", opt1.strip()
        else:
            pre, post = "", ""
        return _format_keys(keys, textual=False, pre=pre, post=post)

    def _rep_citet(m: re.Match) -> str:
        opt1, keys = m.group(1), m.group(2)
        post = opt1.strip() if opt1 is not None else ""
        return _format_keys(keys, textual=True, post=post)

    text = re.sub(r"\\citep(?:\[([^\]]*)\])?(?:\[([^\]]*)\])?\{([^}]+)\}", _rep_citep, text)
    text = re.sub(r"\\citet(?:\[([^\]]*)\])?\{([^}]+)\}", _rep_citet, text)
    text = re.sub(r"\\cite(?:\[([^\]]*)\])?\{([^}]+)\}", lambda m: _format_keys(m.group(2), textual=False, post=(m.group(1) or "").strip()), text)
    return text


def verify_citations_1to1(tex: str, bib: Dict[str, Dict[str, str]]) -> Tuple[List[str], List[str]]:
    """Verify every in-text citation maps 1:1 to references.bib (0 uncited, 0 broken)."""
    cited: List[str] = []
    for m in re.finditer(r"\\cite[pt]?(?:\[[^\]]*\]){0,2}\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            ks = k.strip()
            if ks and ks not in cited:
                cited.append(ks)
    broken = [k for k in cited if k not in bib]
    uncited = [k for k in bib if k not in cited]
    return broken, uncited


def _clean_latex_inline(text: str, bib: Dict[str, Dict[str, str]], for_html: bool = True) -> str:
    """Convert LaTeX inline markup, citations, & math symbols into clean HTML or plain text."""
    s = _expand_citations(text.strip(), bib)
    s = s.replace(r"\&", "&").replace(r"\%", "%").replace(r"\_", "_")
    s = s.replace(r"\"U", "Ü").replace(r"\"{U}", "Ü").replace(r"\^{e}", "ê")
    s = s.replace("``", "\u201c").replace("''", "\u201d")
    s = s.replace("---", "—").replace("--", "–")
    s = s.replace(r"\,", " ").replace(r"\ ", " ")
    s = s.replace(r"\LaTeX", "LaTeX")

    # Replace \ref{...} with readable numbers
    ref_map = {
        "tab:params": "1",
        "tab:validation": "2",
        "tab:design": "3",
        "tab:morph": "4",
        "tab:controls": "5",
        "fig:workflow": "1",
        "fig:morphologies": "2",
        "fig:spatial": "3",
        "fig:temporal": "4",
        "fig:seeds": "5",
        "fig:morphology_comp": "6",
        "fig:convergence": "7",
        "eq:gs_u": "1",
        "eq:gs_v": "2",
    }
    for k, v in ref_map.items():
        s = s.replace(f"~\\ref{{{k}}}", f" {v}").replace(f"\\ref{{{k}}}", v)

    # Common math tokens -> clean Unicode (longer commands before prefixes like \le)
    math_subs = [
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"\left[", "["),
        (r"\right]", "]"),
        (r"\times", "×"),
        (r"\pm", "±"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\approx", "≈"),
        (r"\sim", "∼"),
        (r"\to", "→"),
        (r"\infty", "∞"),
        (r"\Delta", "Δ"),
        (r"\nabla", "∇"),
        (r"\partial", "∂"),
        (r"\Omega", "Ω"),
        (r"\alpha", "α"),
        (r"\lambda", "λ"),
        (r"\phi", "φ"),
        (r"\chi", "χ"),
        (r"\rho", "ρ"),
        (r"\xi", "ξ"),
        (r"\eta", "η"),
        (r"\sigma", "σ"),
        (r"\tau", "τ"),
        (r"\mu", "μ"),
        (r"\theta", "θ"),
        (r"\kappa", "κ"),
        (r"\frac{\pi}{8}", "π/8"),
        (r"\pi", "π"),
        (r"\sum", "∑"),
        (r"\cdot", "·"),
        (r"\max", "max"),
        (r"\min", "min"),
        (r"\log", "log"),
        (r"\cos", "cos"),
        (r"\bar{p}", "p̄"),
        (r"\bar{V}", "V̄"),
        (r"\bar{\chi}", "χ̄"),
        (r"\hat{V}", "V̂"),
        (r"\binom{135}{2}", "C(135, 2)"),
        (r"\frac{1}{2}", "½"),
        (r"\frac{F}{F+k}", "F/(F+k)"),
        (r"\sqrt{1 - 4(F+k)^2/F}", "√(1 − 4(F+k)²/F)"),
        (r"\sqrt{2}", "√2"),
        (r"\in", "∈"),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\mathbf{x}", "x"),
        (r"\mathbf{k}", "k"),
        (r"\|", "‖"),
        (r"{,}", ","),
    ]
    for old, new in math_subs:
        s = s.replace(old, new)
    s = s.replace("~", " ")

    # Unwrap \mathrm{...} and \text{...} first so nested \textbf{... $V_{\mathrm{th}}$ ...} stays flat
    for _ in range(3):
        s = re.sub(r"\\(?:mathrm|text)\{([^{}]*)\}", r"\1", s)

    if for_html:
        s = escape(s)
        for _ in range(3):
            s = re.sub(r"\\textbf\{((?:[^{}]|\{[^{}]*\})*)\}", r"<strong>\1</strong>", s)
            s = re.sub(r"\\textit\{((?:[^{}]|\{[^{}]*\})*)\}", r"<em>\1</em>", s)
            s = re.sub(r"\\texttt\{([^{}]*)\}", r"<code>\1</code>", s)
            s = re.sub(r"\\url\{([^{}]*)\}", r'<a href="\1">\1</a>', s)

        def _fmt_math(m: re.Match) -> str:
            inner = m.group(1)
            inner = re.sub(r"\\mathbf\{([^{}]*)\}", r'<strong style="font-style:normal">\1</strong>', inner)
            inner = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", inner)
            inner = re.sub(r"\^([0-9a-zA-Z\*\-\+])", r"<sup>\1</sup>", inner)
            inner = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", inner)
            inner = re.sub(r"_([0-9a-zA-Z])", r"<sub>\1</sub>", inner)
            inner = inner.replace("{", "").replace("}", "")
            return f'<span class="math">{inner}</span>'

        s = re.sub(r"\$([^$]+)\$", _fmt_math, s)
        s = re.sub(r"\\mathbf\{([^{}]*)\}", r"<strong>\1</strong>", s)
        s = s.replace(r"\noindent", "")
    else:
        for _ in range(3):
            s = re.sub(r"\\(?:textbf|textit|texttt|mathbf|url)\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", s)
        s = s.replace("$", "").replace("{", "").replace("}", "").replace(r"\noindent", "")

    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_braced_arg(text: str, cmd: str) -> str:
    """Extract the balanced-brace argument of a LaTeX command such as \\caption{...}."""
    m = re.search(rf"\\{cmd}\{{", text)
    if not m:
        return ""
    start = m.end()
    depth = 1
    i = start
    n = len(text)
    while i < n and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else text[start:].strip()


def parse_tex_blocks(tex: str, bib: Dict[str, Dict[str, str]]) -> Dict[str, object]:
    """Parse structured blocks (title, abstract, numbered/unnumbered sections, tables, figures, lists, refs)."""
    body_match = re.search(r"\\begin\{document\}(.*)\\end\{document\}", tex, re.S)
    assert body_match, "Could not find document body in research_paper.tex"
    body = body_match.group(1)

    abs_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S)
    abstract_text = abs_match.group(1).strip() if abs_match else ""

    kw_match = re.search(r"\\noindent\\textbf\{Keywords:\}(.*?)(?=\\section)", body, re.S)
    keywords_text = kw_match.group(1).strip() if kw_match else ""

    date_match = re.search(r"\\date\{([^}]+)\}", tex)
    date_str = date_match.group(1).strip() if date_match else "2026-12-28"

    # Split from first \section onward
    first_sec = body.find(r"\section{")
    rest = body[first_sec:]

    elements: List[Dict[str, object]] = []
    pos = 0
    _braced = r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}"
    pattern = re.compile(
        rf"(\\section\*?{_braced}|\\subsection\*?{_braced}|\\begin\{{table\}}.*?\\end\{{table\}}|"
        r"\\begin\{figure\}.*?\\end\{figure\}|\\begin\{align\}.*?\\end\{align\}|"
        r"\\begin\{itemize\}.*?\\end\{itemize\}|\\begin\{enumerate\}.*?\\end\{enumerate\}|"
        r"\\bibliographystyle\{[^}]+\}|\\bibliography\{[^}]+\})",
        re.S,
    )

    def _add_paragraphs(chunk: str) -> None:
        for para in re.split(r"\n\s*\n", chunk.strip()):
            p = para.strip()
            if p:
                elements.append({"type": "paragraph", "text": p})

    for m in pattern.finditer(rest):
        if m.start() > pos:
            _add_paragraphs(rest[pos : m.start()])
        tok = m.group(0)
        if tok.startswith(r"\section*{"):
            elements.append({"type": "h1_unnumbered", "text": tok[10:-1]})
        elif tok.startswith(r"\section{"):
            elements.append({"type": "h1", "text": tok[9:-1]})
        elif tok.startswith(r"\subsection*{"):
            elements.append({"type": "h2_unnumbered", "text": tok[13:-1]})
        elif tok.startswith(r"\subsection{"):
            elements.append({"type": "h2", "text": tok[12:-1]})
        elif tok.startswith(r"\begin{align}"):
            elements.append({"type": "equations"})
        elif tok.startswith(r"\begin{table}"):
            cap_text = _extract_braced_arg(tok, "caption")
            tab_m = re.search(r"\\begin\{tabular\}\{(?:[^{}]|\{[^{}]*\})*\}(.*?)\\end\{tabular\}", tok, re.S)
            rows_raw = tab_m.group(1) if tab_m else ""
            rows_clean = []
            for ln in rows_raw.split(r"\\"):
                ln_s = re.sub(r"\\(?:toprule|midrule|bottomrule)", "", ln).strip()
                if not ln_s:
                    continue
                cols = [c.strip() for c in re.split(r"(?<!\\)&", ln_s)]
                rows_clean.append(cols)
            elements.append({
                "type": "table",
                "caption": cap_text,
                "rows": rows_clean,
            })
        elif tok.startswith(r"\begin{figure}"):
            img_m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tok)
            cap_text = _extract_braced_arg(tok, "caption")
            elements.append({
                "type": "figure",
                "path": img_m.group(1).strip() if img_m else "",
                "caption": cap_text,
            })
        elif tok.startswith(r"\begin{itemize}") or tok.startswith(r"\begin{enumerate}"):
            ordered = tok.startswith(r"\begin{enumerate}")
            items = [it.strip() for it in re.split(r"\\item\b", tok)[1:]]
            items = [re.sub(r"\\end\{(?:itemize|enumerate)\}.*", "", it, flags=re.S).strip() for it in items]
            elements.append({"type": "list", "ordered": ordered, "items": items})
        elif tok.startswith(r"\bibliographystyle{"):
            pass
        elif tok.startswith(r"\bibliography{"):
            # Sort BibTeX entries alphabetically by first author surname, then year
            sorted_entries = sorted(
                bib.values(),
                key=lambda e: (
                    _parse_authors(e.get("author", ""))[0][0].lower() if _parse_authors(e.get("author", "")) else "",
                    e.get("year", ""),
                    e.get("title", "").lower(),
                ),
            )
            elements.append({"type": "h1_unnumbered", "text": "References"})
            elements.append({"type": "references", "entries": sorted_entries})
        pos = m.end()

    if pos < len(rest):
        _add_paragraphs(rest[pos:])

    return {
        "title": "Numerical Robustness of Pattern Formation in Reaction–Diffusion Systems: A Sensitivity Study of the Gray–Scott Model",
        "author": "Chia-Hao Chen",
        "affiliation": "Independent Researcher",
        "email": "csf901433@gmail.com",
        "date": date_str,
        "abstract": abstract_text,
        "keywords": keywords_text,
        "elements": elements,
    }


def build_html(doc: Dict[str, object], bib: Dict[str, Dict[str, str]]) -> str:
    """Render structured manuscript into journal-ready print HTML5."""
    html_parts: List[str] = [
        f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{escape(str(doc['title']))}</title>
<style>
@page {{
  size: letter;
  margin: 0.85in 0.85in 0.9in 0.85in;
  @top-left {{
    content: "GrayScott-Bench — Reaction–Diffusion Robustness Study";
    font-family: "DejaVu Sans", Arial, sans-serif;
    font-size: 8pt;
    color: #64748b;
  }}
  @top-right {{
    content: "Chen (2026)";
    font-family: "DejaVu Sans", Arial, sans-serif;
    font-size: 8pt;
    color: #64748b;
  }}
  @bottom-center {{
    content: counter(page);
    font-family: "DejaVu Sans", Arial, sans-serif;
    font-size: 9pt;
    color: #334155;
  }}
}}
@page :first {{
  @top-left {{ content: none; }}
  @top-right {{ content: none; }}
}}
body {{
  font-family: "DejaVu Serif", Georgia, serif;
  font-size: 10.2pt;
  line-height: 1.52;
  color: #181e26;
  margin: 0;
}}
.header-block {{
  border-bottom: 2.2pt solid #0f172a;
  padding-bottom: 12pt;
  margin-bottom: 14pt;
}}
.kicker {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 8.5pt;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #0072b2;
  margin-bottom: 6pt;
}}
h1.paper-title {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 17pt;
  line-height: 1.24;
  font-weight: 700;
  color: #0f172a;
  margin: 0 0 8pt 0;
}}
.author-line {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 10.5pt;
  font-weight: 600;
  color: #1e293b;
  margin: 0 0 2pt 0;
}}
.affil-line {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 9pt;
  color: #475569;
  font-style: italic;
  margin: 0;
}}
.abstract-box {{
  background: #f8fafc;
  border-left: 3.5pt solid #0072b2;
  padding: 11pt 14pt;
  margin: 12pt 0 11pt 0;
  font-size: 9.6pt;
  line-height: 1.48;
  break-inside: avoid;
  page-break-inside: avoid;
}}
.abstract-title {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 9.5pt;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #0072b2;
  margin-bottom: 5pt;
}}
.keywords {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 8.8pt;
  color: #334155;
  margin: 0 0 14pt 0;
}}
h2 {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 12pt;
  font-weight: 700;
  color: #0f172a;
  border-bottom: 0.75pt solid #cbd5e1;
  padding-bottom: 3pt;
  margin: 16pt 0 8pt 0;
  break-after: avoid;
  page-break-after: avoid;
}}
h3 {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 10.4pt;
  font-weight: 700;
  color: #1e293b;
  margin: 12pt 0 5pt 0;
  break-after: avoid;
  page-break-after: avoid;
}}
p {{
  margin: 0 0 8pt 0;
  text-align: justify;
  orphans: 3;
  widows: 3;
}}
ul, ol {{
  margin: 4pt 0 10pt 0;
  padding-left: 18pt;
}}
li {{
  margin-bottom: 4.5pt;
  text-align: justify;
}}
code {{
  font-family: "DejaVu Sans Mono", monospace;
  font-size: 8.6pt;
  background: #f1f5f9;
  padding: 0.5pt 3pt;
  border-radius: 2pt;
}}
.math {{
  font-family: "DejaVu Serif", Georgia, serif;
  font-style: italic;
}}
.eq-block {{
  background: #f8fafc;
  border: 0.75pt solid #e2e8f0;
  border-radius: 4pt;
  padding: 9pt 16pt;
  margin: 10pt 0 12pt 0;
  font-family: "DejaVu Serif", Georgia, serif;
  font-size: 10.6pt;
  break-inside: avoid;
  page-break-inside: avoid;
}}
.eq-row {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin: 4pt 0;
}}
.eq-num {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 9.2pt;
  color: #475569;
}}
figure {{
  margin: 12pt 0 15pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}}
figure img {{
  width: 100%;
  height: auto;
  display: block;
  border: 0.6pt solid #cbd5e1;
}}
figcaption {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 8.5pt;
  line-height: 1.42;
  color: #334155;
  margin-top: 6pt;
  text-align: justify;
}}
.table-wrap {{
  margin: 12pt 0 15pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}}
.table-cap {{
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 9pt;
  font-weight: 700;
  color: #0f172a;
  margin-bottom: 5pt;
  break-after: avoid;
  page-break-after: avoid;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  font-family: "DejaVu Sans", Arial, sans-serif;
  font-size: 8.1pt;
  line-height: 1.35;
}}
thead {{
  display: table-header-group;
}}
tr {{
  break-inside: avoid;
  page-break-inside: avoid;
}}
thead th {{
  border-top: 1.4pt solid #0f172a;
  border-bottom: 0.9pt solid #0f172a;
  padding: 5pt 5pt;
  text-align: left;
  background: #f8fafc;
  font-weight: 700;
}}
tbody td {{
  padding: 4.5pt 5pt;
  border-bottom: 0.4pt solid #e2e8f0;
  vertical-align: top;
}}
tbody tr:last-child td {{
  border-bottom: 1.4pt solid #0f172a;
}}
.ref-item {{
  font-size: 8.9pt;
  line-height: 1.42;
  padding-left: 22pt;
  text-indent: -22pt;
  margin-bottom: 5pt;
  text-align: left;
  break-inside: avoid;
  page-break-inside: avoid;
}}
.ref-item a, p a {{
  color: #0072b2;
  text-decoration: none;
}}
</style>
</head>
<body>
<div class="header-block">
  <div class="kicker">Computational Biology &bull; Nonlinear Dynamical Systems &bull; Scientific Computing</div>
  <h1 class="paper-title">{escape(str(doc['title']))}</h1>
  <p class="author-line">{escape(str(doc['author']))}</p>
  <p class="affil-line">{escape(str(doc['affiliation']))} &bull; Corresponding Email: {escape(str(doc['email']))} &bull; {escape(str(doc['date']))}</p>
</div>
<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  {_clean_latex_inline(str(doc['abstract']), bib, for_html=True)}
</div>
<p class="keywords"><strong>Keywords:</strong> {_clean_latex_inline(str(doc['keywords']), bib, for_html=True)}</p>
"""
    ]

    sec_num = 0
    sub_num = 0
    fig_num = 0
    tab_num = 0

    for el in doc["elements"]:  # type: ignore[index]
        t = el["type"]
        if t == "h1":
            sec_num += 1
            sub_num = 0
            html_parts.append(f"<h2>{sec_num}. {_clean_latex_inline(el['text'], bib, True)}</h2>")
        elif t == "h1_unnumbered":
            sub_num = 0
            html_parts.append(f"<h2>{_clean_latex_inline(el['text'], bib, True)}</h2>")
        elif t == "h2":
            sub_num += 1
            html_parts.append(f"<h3>{sec_num}.{sub_num} {_clean_latex_inline(el['text'], bib, True)}</h3>")
        elif t == "h2_unnumbered":
            html_parts.append(f"<h3>{_clean_latex_inline(el['text'], bib, True)}</h3>")
        elif t == "paragraph":
            html_parts.append(f"<p>{_clean_latex_inline(el['text'], bib, True)}</p>")
        elif t == "equations":
            html_parts.append(
                """<div class="eq-block">
  <div class="eq-row"><span><em>∂U / ∂t</em> = <em>D<sub>u</sub></em> ∇²<em>U</em> − <em>UV</em>² + <em>F</em>(1 − <em>U</em>)</span><span class="eq-num">(1)</span></div>
  <div class="eq-row"><span><em>∂V / ∂t</em> = <em>D<sub>v</sub></em> ∇²<em>V</em> + <em>UV</em>² − (<em>F</em> + <em>k</em>)<em>V</em></span><span class="eq-num">(2)</span></div>
</div>"""
            )
        elif t == "list":
            tag = "ol" if el["ordered"] else "ul"
            items_html = "".join(f"<li>{_clean_latex_inline(it, bib, True)}</li>" for it in el["items"])
            html_parts.append(f"<{tag}>{items_html}</{tag}>")
        elif t == "table":
            tab_num += 1
            rows = el["rows"]
            head = "".join(f"<th>{_clean_latex_inline(c, bib, True)}</th>" for c in rows[0])
            body_rows = []
            for r in rows[1:]:
                tds = "".join(f"<td>{_clean_latex_inline(c, bib, True)}</td>" for c in r)
                body_rows.append(f"<tr>{tds}</tr>")
            html_parts.append(
                f"""<div class="table-wrap">
  <div class="table-cap">Table {tab_num}. {_clean_latex_inline(el['caption'], bib, True)}</div>
  <table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>
</div>"""
            )
        elif t == "figure":
            fig_num += 1
            img_path = (MANUSCRIPT_DIR / el["path"]).resolve()
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            html_parts.append(
                f"""<figure>
  <img src="data:image/png;base64,{b64}" alt="Figure {fig_num}"/>
  <figcaption><strong>Figure {fig_num}.</strong> {_clean_latex_inline(el['caption'], bib, True)}</figcaption>
</figure>"""
            )
        elif t == "references":
            for entry in el["entries"]:
                html_parts.append(f'<p class="ref-item">{format_apa_reference(entry, for_html=True)}</p>')

    # Append Supplementary Material section with Fig S1
    supp_img = (RESEARCH_ROOT / "figures" / "supplementary" / "figS1_temporal_trajectories.png").resolve()
    if supp_img.exists():
        b64_s1 = base64.b64encode(supp_img.read_bytes()).decode("ascii")
        html_parts.append(
            f"""<h2>Supplementary Material</h2>
<figure>
  <img src="data:image/png;base64,{b64_s1}" alt="Supplementary Figure S1"/>
  <figcaption><strong>Supplementary Figure S1.</strong> Temporal trajectories of pattern area fraction φ<sub>V</sub>(t) from T = 0 to T = 2000 (seed 101, medium CFL) across spatial resolutions N ∈ {{128, 256, 512}} for Spots (A), Labyrinth (B), and Coral (C).</figcaption>
</figure>"""
        )

    html_parts.append("</body></html>")
    return "\n".join(html_parts)


def build_docx(doc: Dict[str, object], bib: Dict[str, Dict[str, str]], out_path: Path) -> None:
    """Create a valid, editable OOXML .docx manuscript directly from parsed TeX structure."""
    p_xml: List[str] = []

    def add_p(text: str, style: str = "Normal", bold: bool = False, italic: bool = False) -> None:
        rpr = ""
        if bold or italic:
            rpr = "<w:rPr>" + ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "") + "</w:rPr>"
        p_xml.append(
            f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr>'
            f"<w:r>{rpr}<w:t xml:space=\"preserve\">{xml_escape(text)}</w:t></w:r></w:p>"
        )

    def add_table(rows: List[List[str]]) -> None:
        trs = []
        for r_idx, row in enumerate(rows):
            tcs = []
            for cell in row:
                txt = _clean_latex_inline(cell, bib, for_html=False)
                rpr = "<w:rPr><w:b/></w:rPr>" if r_idx == 0 else ""
                tcs.append(
                    f'<w:tc><w:p><w:r>{rpr}<w:t xml:space="preserve">{xml_escape(txt)}</w:t></w:r></w:p></w:tc>'
                )
            trs.append("<w:tr>" + "".join(tcs) + "</w:tr>")
        p_xml.append(
            '<w:tbl><w:tblPr><w:tblBorders>'
            '<w:top w:val="single" w:sz="6" w:color="334155"/>'
            '<w:bottom w:val="single" w:sz="6" w:color="334155"/>'
            '<w:insideH w:val="single" w:sz="4" w:color="CBD5E1"/>'
            "</w:tblBorders></w:tblPr>" + "".join(trs) + "</w:tbl>"
        )

    add_p(str(doc["title"]), style="Title", bold=True)
    add_p(f"{doc['author']} — {doc['affiliation']} ({doc['email']}) | {doc['date']}", italic=True)
    add_p("Abstract", style="Heading1", bold=True)
    add_p(_clean_latex_inline(str(doc["abstract"]), bib, False))
    add_p("Keywords: " + _clean_latex_inline(str(doc["keywords"]), bib, False), italic=True)

    sec_num = 0
    sub_num = 0
    fig_num = 0
    tab_num = 0

    for el in doc["elements"]:  # type: ignore[index]
        t = el["type"]
        if t == "h1":
            sec_num += 1
            sub_num = 0
            add_p(f"{sec_num}. {_clean_latex_inline(el['text'], bib, False)}", style="Heading1", bold=True)
        elif t == "h1_unnumbered":
            sub_num = 0
            add_p(_clean_latex_inline(el["text"], bib, False), style="Heading1", bold=True)
        elif t == "h2":
            sub_num += 1
            add_p(f"{sec_num}.{sub_num} {_clean_latex_inline(el['text'], bib, False)}", style="Heading2", bold=True)
        elif t == "h2_unnumbered":
            add_p(_clean_latex_inline(el["text"], bib, False), style="Heading2", bold=True)
        elif t == "paragraph":
            add_p(_clean_latex_inline(el["text"], bib, False))
        elif t == "equations":
            add_p("∂U/∂t = Du ∇²U − U V² + F(1 − U)    (1)", italic=True)
            add_p("∂V/∂t = Dv ∇²V + U V² − (F + k)V    (2)", italic=True)
        elif t == "list":
            for idx, it in enumerate(el["items"], start=1):
                prefix = f"{idx}. " if el["ordered"] else "• "
                add_p(prefix + _clean_latex_inline(it, bib, False))
        elif t == "table":
            tab_num += 1
            add_p(f"Table {tab_num}. {_clean_latex_inline(el['caption'], bib, False)}", bold=True)
            add_table(el["rows"])
        elif t == "figure":
            fig_num += 1
            add_p(
                f"[Figure {fig_num} — Source: {el['path']}] {_clean_latex_inline(el['caption'], bib, False)}",
                italic=True,
            )
        elif t == "references":
            for entry in el["entries"]:
                add_p(format_apa_reference(entry, for_html=False))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        + "".join(p_xml)
        + '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
        "</w:body></w:document>"
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:styleId="Normal"><w:name w:val="Normal"/>'
        '<w:rPr><w:rFonts w:ascii="Georgia" w:hAnsi="Georgia"/><w:sz w:val="22"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/>'
        '<w:rPr><w:b/><w:sz w:val="34"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/>'
        '<w:rPr><w:b/><w:sz w:val="26"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/>'
        '<w:rPr><w:b/><w:sz w:val="24"/></w:rPr></w:style>'
        "</w:styles>"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/styles.xml", styles_xml)


def main() -> int:
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = parse_bibtex(BIB_PATH)
    broken, uncited = verify_citations_1to1(tex, bib)
    if broken or uncited:
        print(f"Citation audit failed! broken={broken}, uncited={uncited}", file=sys.stderr)
        return 1
    print(f"Citation audit PASS: {len(bib)}/{len(bib)} BibTeX entries mapped 1:1 with zero broken or uncited keys.")

    doc = parse_tex_blocks(tex, bib)
    abs_words = len(re.findall(r"\b[\w\-\u2013\.]+\b", _clean_latex_inline(str(doc["abstract"]), bib, False)))
    print(f"Abstract word count: {abs_words} words")

    # 1. Build DOCX
    build_docx(doc, bib, DOCX_PATH)
    print(f"Built DOCX -> {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")

    # 2. Build HTML & compile to PDF via headless Chromium
    html = build_html(doc, bib)
    HTML_PATH.write_text(html, encoding="utf-8")

    chromium_bin = find_chromium_binary()
    if chromium_bin is None:
        print(
            "Error: No Chromium/Chrome/Edge binary found. Set CHROMIUM_BIN env var or install Chromium.",
            file=sys.stderr,
        )
        return 1

    cmd = [
        str(chromium_bin),
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        f"--print-to-pdf={PDF_PATH}",
        "--no-pdf-header-footer",
        HTML_PATH.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not PDF_PATH.exists():
        print("Chromium PDF error:", res.stderr, file=sys.stderr)
        return 1

    # Clean temporary HTML render artifact
    HTML_PATH.unlink(missing_ok=True)

    # Count pages directly from PDF structure (/Type /Page)
    pdf_bytes = PDF_PATH.read_bytes()
    n_pages = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
    word_count = len(re.findall(r"\b\w+\b", _clean_latex_inline(tex, bib, False)))
    print(f"Built PDF  -> {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes, {n_pages} pages, ~{word_count} words)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
