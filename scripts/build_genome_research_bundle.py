"""Build the complete Genome Research Method Article submission bundle in submission_genome_research/.
Generates:
  - submission_genome_research/source_tex/main_gr.tex (+ v2_results.tex, references.bib)
  - submission_genome_research/source_tex/supplemental_gr.tex
  - submission_genome_research/PhysWave_GenomeResearch_Manuscript.pdf
  - submission_genome_research/PhysWave_GenomeResearch_Supplemental_Material.pdf
  - submission_genome_research/Cover_Letter_GenomeResearch.pdf
  - submission_genome_research/PhysWave_Supplemental_Code_v0.2.0.zip
  - submission_genome_research/figures/ (standalone Fig 1-6 PDFs & PNGs)
"""
from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT_DIR = ROOT / "manuscript"
FIG_DIR = ROOT / "figures"
BUNDLE = ROOT / "submission_genome_research"
SRC_TEX = BUNDLE / "source_tex"
TEX_BIN = Path(r"D:\texlive\2026\bin\windows")


def build_main_gr_tex() -> Path:
    src = (MANUSCRIPT_DIR / "main.tex").read_text(encoding="utf-8")

    # 1. Switch natbib to Author-Year (round, authoryear) + plainnat
    src = src.replace(
        r"\usepackage[super,comma,sort&compress]{natbib}",
        r"\usepackage[round,authoryear]{natbib}",
    )
    src = src.replace(r"\bibliographystyle{unsrtnat}", r"\bibliographystyle{plainnat}")

    # 2. Convert \cite{...} -> \citep{...} for clean Author-Year parenthetical citations
    src = re.sub(r"\\cite\{([^}]+)\}", r"\\citep{\1}", src)

    # 3. Adjust relative figure paths from ../figures/ to ../../figures/
    src = src.replace("../figures/", "../../figures/")

    # 4. Add Genome Research Title Page block (Category, Running Title <= 50 chars, Keywords)
    old_title_block = r"""\begin{document}
\maketitle

\section*{Abstract}"""
    new_title_block = r"""\begin{document}
\begin{center}
  {\small\textsc{Method Article --- Submission to \textit{Genome Research}}}\\[6pt]
\end{center}
\maketitle
\begin{center}
  \small\textbf{Running title:} PhysWave: multi-scale spatial remodeling\\[4pt]
  \small\textbf{Keywords:} spatial transcriptomics; spectral graph wavelets; cohort inference; composition adjustment; lung adenocarcinoma
\end{center}
\vspace{6pt}

\section*{Abstract}"""
    assert old_title_block in src, "Title block anchor not found"
    src = src.replace(old_title_block, new_title_block, 1)

    # 5. Add mandatory titled Introduction section after \clearpage
    intro_anchor = "\\clearpage\n\nSpatial transcriptomics can reveal"
    assert intro_anchor in src, "Introduction anchor not found"
    src = src.replace(intro_anchor, "\\clearpage\n\n\\section*{Introduction}\nSpatial transcriptomics can reveal", 1)

    # 6. Combine Data availability + Code availability into Genome Research's "Data Access" section
    src = src.replace(r"\section*{Data availability}", r"\section*{Data Access}")
    src = src.replace(
        r"\section*{Code availability}",
        r"\subsection*{Software and Supplemental Code}",
    )
    src = src.replace(
        "These revision-specific materials have not yet been deposited in a public release.",
        "The complete reproducible codebase, 82-test verification suite, paired analysis CLI, comparator scripts, and figure generators are provided as Supplemental Code (\\texttt{PhysWave\\_Supplemental\\_Code\\_v0.2.0.zip}) and will be tagged as release \\texttt{v0.2.0} at \\url{https://github.com/XG221B/physwave} prior to publication.",
    )

    # 7. Rename Competing interests -> Competing Interest Statement (Genome Research heading)
    src = src.replace(r"\section*{Competing interests}", r"\section*{Competing Interest Statement}")
    src = src.replace("Supplementary Fig.~", "Supplemental Fig.~")
    src = src.replace("Supplementary Figures~", "Supplemental Figures~")
    src = src.replace("Supplementary Table~", "Supplemental Table~")
    src = src.replace("Supplementary Tables~", "Supplemental Tables~")

    out = SRC_TEX / "main_gr.tex"
    out.write_text(src, encoding="utf-8")
    return out


def build_supp_gr_tex() -> Path:
    src = (MANUSCRIPT_DIR / "supplementary.tex").read_text(encoding="utf-8")
    src = src.replace("../figures/", "../../figures/")
    src = src.replace(r"\textbf{Supplementary Information}", r"\textbf{Supplemental Material}")
    src = src.replace("Supplementary Figure", "Supplemental Figure")
    src = src.replace("Supplementary Tables", "Supplemental Tables")
    src = src.replace("Supplementary Table", "Supplemental Table")
    out = SRC_TEX / "supplemental_gr.tex"
    out.write_text(src, encoding="utf-8")
    return out


def compile_tex(tex_path: Path, run_bibtex: bool = False) -> tuple[int, int, int, list[str]]:
    cwd = tex_path.parent
    stem = tex_path.stem
    log_out = cwd / f"{stem}_compile.log"
    with open(log_out, "w", encoding="utf-8") as lf:
        subprocess.run([str(TEX_BIN / "pdflatex.exe"), "-interaction=nonstopmode", tex_path.name], cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, check=False)
        if run_bibtex:
            subprocess.run([str(TEX_BIN / "bibtex.exe"), stem], cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, check=False)
            subprocess.run([str(TEX_BIN / "pdflatex.exe"), "-interaction=nonstopmode", tex_path.name], cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, check=False)
        subprocess.run([str(TEX_BIN / "pdflatex.exe"), "-interaction=nonstopmode", tex_path.name], cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, check=False)

    log_txt = (cwd / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
    errs = [l for l in log_txt.splitlines() if l.startswith("!")]
    undef = [l for l in log_txt.splitlines() if "Undefined" in l or ("Citation" in l and "undefined" in l.lower())]
    overfull = [l for l in log_txt.splitlines() if "Overfull \\hbox" in l]
    pages = re.findall(r"Output written on .*?\((\d+) pages", log_txt)
    return len(errs), len(undef), len(overfull), pages


def build_code_zip() -> Path:
    zpath = BUNDLE / "PhysWave_Supplemental_Code_v0.2.0.zip"
    include_roots = ["src", "tests", "examples", "scripts"]
    include_files = ["pyproject.toml", "README.md", "LICENSE", "figures/plot_style.py"]
    fig_scripts = sorted(FIG_DIR.glob("make_*.py"))

    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in include_files:
            p = ROOT / rel
            if p.exists():
                zf.write(p, f"physwave_v0.2.0/{rel}")
        for p in fig_scripts:
            zf.write(p, f"physwave_v0.2.0/figures/{p.name}")
        for d in include_roots:
            base = ROOT / d
            if not base.exists():
                continue
            for fp in sorted(base.rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix not in (".pyc", ".pyo"):
                    zf.write(fp, f"physwave_v0.2.0/{fp.relative_to(ROOT).as_posix()}")
    return zpath


def copy_standalone_figures() -> int:
    out_fig = BUNDLE / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    names = [
        "fig1_method_overview",
        "fig2_simulation_benchmarks",
        "fig3_ad_visium",
        "fig4_xenium_tnbc",
        "fig5_stereoseq_regeneration",
        "fig6_luad_progression",
    ]
    copied = 0
    for nm in names:
        for ext in (".pdf", ".png"):
            src = FIG_DIR / f"{nm}{ext}"
            if src.exists():
                shutil.copy2(src, out_fig / f"{nm}{ext}")
                copied += 1
    return copied


def main() -> None:
    SRC_TEX.mkdir(parents=True, exist_ok=True)
    shutil.copy2(MANUSCRIPT_DIR / "v2_results.tex", SRC_TEX / "v2_results.tex")
    shutil.copy2(MANUSCRIPT_DIR / "references.bib", SRC_TEX / "references.bib")

    main_tex = build_main_gr_tex()
    supp_tex = build_supp_gr_tex()
    cover_tex = SRC_TEX / "Cover_Letter_GenomeResearch.tex"

    e1, u1, o1, p1 = compile_tex(main_tex, run_bibtex=True)
    e2, u2, o2, p2 = compile_tex(supp_tex, run_bibtex=False)
    e3, u3, o3, p3 = compile_tex(cover_tex, run_bibtex=False)

    shutil.copy2(SRC_TEX / "main_gr.pdf", BUNDLE / "PhysWave_GenomeResearch_Manuscript.pdf")
    shutil.copy2(SRC_TEX / "supplemental_gr.pdf", BUNDLE / "PhysWave_GenomeResearch_Supplemental_Material.pdf")
    shutil.copy2(SRC_TEX / "Cover_Letter_GenomeResearch.pdf", BUNDLE / "Cover_Letter_GenomeResearch.pdf")

    zpath = build_code_zip()
    n_figs = copy_standalone_figures()

    print(f"MAIN_GR: pages={p1}, errs={e1}, undef={u1}, overfull={o1}")
    print(f"SUPP_GR: pages={p2}, errs={e2}, undef={u2}, overfull={o2}")
    print(f"COVER_GR: pages={p3}, errs={e3}, undef={u3}, overfull={o3}")
    print(f"CODE_ZIP: {zpath.name} ({zpath.stat().st_size / 1024:.1f} KB)")
    print(f"STANDALONE_FIGS: {n_figs} files copied")


if __name__ == "__main__":
    main()
