"""Build the complete submission-ready Genome Biology (Method Article) bundle in submission_genome_biology/.
Compiles Main Manuscript, Supplementary Information, and Cover Letter via TeX Live 2026,
copies standalone main figures (PDF + PNG), verifies 0 errors / 0 undefined refs / 0 overfull hboxes,
and packages PhysWave_Supplemental_Code_v0.3.0.zip.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEX_BIN = Path(r"D:\texlive\2026\bin\windows")
PDFLATEX = str(TEX_BIN / "pdflatex.exe")
BIBTEX = str(TEX_BIN / "bibtex.exe")

OUT = ROOT / "submission_genome_biology"
SRC_TEX = OUT / "source_tex"
FIG_OUT = OUT / "figures"

COVER_LETTER_TEX = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=1in]{geometry}
\usepackage{parskip}
\usepackage{amsmath}
\usepackage{hyperref}
\usepackage{microtype}
\hypersetup{colorlinks=true, urlcolor=blue, linkcolor=blue}
\pagestyle{empty}

\begin{document}

\noindent\textbf{Chaohao Liu}\\
Independent Researcher, Suzhou, China\\
ORCID: \href{https://orcid.org/0009-0003-4341-2494}{0009-0003-4341-2494}\\
E-mail: \href{mailto:chaohao221@163.com}{chaohao221@163.com}

\vspace{1em}
\noindent December 12, 2026

\vspace{1em}
\noindent\textbf{To the Editors of \textit{Genome Biology}}\\
Method Article Submission

\vspace{1em}
\noindent Dear Editors,

I am pleased to submit our Method manuscript, \textbf{``Alignment-free multi-scale inference of differential spatial remodeling in tissue cohorts''}, for consideration as a Method article in \textit{Genome Biology}.

A central challenge in clinical spatial transcriptomics is testing whether gene expression architecture differs between patient cohorts across unaligned tissue sections. Existing workflows suffer from three coupled statistical pitfalls: spot-level pseudo-replication (calling 87--97\% of genes across real cohorts), cell-type composition shifts masquerading as spatial remodeling, and negative-binomial count mean--variance coupling. Moreover, multi-sample domain-interaction methods depend on discrete clusters that remain shared across conditions and can fail structurally when disease or therapy eliminates canonical compartments.

We introduce \textbf{PhysWave}, an alignment-free framework that evaluates wavelength-indexed spectral wavelets on physical finite-volume tissue meshes ($\mu\mathrm{m}^{-2}$), projects out a tissue-composition basis exactly within each spatial band, removes spatially white count noise via zero-extra-product high-frequency debiasing, and performs strict patient-replicated inference.

Key advances demonstrated in the manuscript include:
\begin{itemize}
  \item \textbf{Calibrated deconfounding and head-to-head benchmarking:} Across more than 9,600 simulated cohorts---including 600 matched integer-count cohorts benchmarked directly against Bioconductor \texttt{DESpace2}---PhysWave reduces pure mean-shift false calls from 95.1\% to 5.1\% and pure composition-shift false architecture calls from 63.0\% (\texttt{DESpace2}) to 4.8\%, while substantially outperforming \texttt{DESpace2} (4 and 16 domains) on fine-scale aggregation (30.5\% vs.\ 1.5--5.3\%) and boundary redistribution (48.3\% vs.\ 1.3--8.0\%) and running 11.7$\times$ faster than single-slide \texttt{nnSVG}.
  \item \textbf{Dual flagship clinical cohorts across two organs:} In 20 paired lung adenocarcinoma patients (503,991 Visium CytAssist spots), PhysWave reveals millimeter-scale invasion remodeling (0, 6, and 69 discoveries at 250, 600, and 1,400\,$\mu$m; 13 omnibus hits including mean-DE-invisible \textit{MX1} and \textit{ATF3}). In 39 prostate cancer patients undergoing neoadjuvant androgen deprivation therapy (106,847 fresh-frozen Visium spots), PhysWave identifies 7--44 omnibus and 14--59 macro-scale discoveries with 100\% directional concordance across two hospitals and drug regimens (Tampere and UZ Leuven; Hallmark androgen response $q=0.0017$, same-hospital $p=0.0056$), whereas shared-domain \texttt{edgeR} interaction testing yields zero discoveries because therapy collapses four of six compartments below replicate support.
  \item \textbf{Consistent cross-platform scale--composition trend and sub-GiB scalability:} Across 3.97 million cells and spots spanning six primary cohorts and four technologies (Visium, Xenium 5K, Stereo-seq, and CosMx SMI), measured composition share rises monotonically with physical wavelength. PhysWave scales to 3,251,882 Xenium cells from 44 breast cancer patients in 771.5\,s at 0.984\,GiB peak memory, with label-free NMF-6 achieving $\rho=0.984\text{--}0.996$ concordance against canonical marker compartments.
\end{itemize}

This manuscript is original, has not been published previously, and is not under consideration elsewhere. All code is MIT-licensed and publicly available (\url{https://github.com/XG221B/physwave}), with a complete, self-contained supplemental code archive and automated test suite accompanying this submission. Because this work was conducted independently without external grant or institutional funding, I also respectfully inquire regarding eligibility for \textit{Genome Biology}'s discretionary APC waiver program upon acceptance.

Thank you for your time and consideration.

\vspace{1em}
\noindent Sincerely,\\[0.8em]
\textbf{Chaohao Liu}

\end{document}
"""


def compile_tex(tex_path: Path, run_bib: bool = False) -> dict:
    cwd = tex_path.parent
    stem = tex_path.stem
    subprocess.run([PDFLATEX, "-interaction=nonstopmode", tex_path.name], cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if run_bib:
        subprocess.run([BIBTEX, stem], cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        subprocess.run([PDFLATEX, "-interaction=nonstopmode", tex_path.name], cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    subprocess.run([PDFLATEX, "-interaction=nonstopmode", tex_path.name], cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    log = (cwd / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
    pages = re.findall(r"Output written on .*?\((\d+) pages", log)
    errs = len(re.findall(r"^!", log, re.M))
    undef = len(re.findall(r"Warning: (Citation|Reference) .* undefined", log))
    over = re.findall(r"Overfull \\hbox.*", log)
    return {"pages": pages, "errs": errs, "undef": undef, "overfull": len(over), "over_lines": over}


def build_code_zip(dest: Path) -> None:
    include_dirs = ["src", "tests", "scripts", "figures", "docs"]
    include_files = ["pyproject.toml", "README.md", "LICENSE", "HANDOFF.md"]
    skip_parts = {"__pycache__", ".pytest_cache", ".git"}
    skip_exts = {".pdf", ".png", ".svg", ".pyc", ".npz"}
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in include_files:
            p = ROOT / f
            if p.is_file():
                zf.write(p, f)
        for d in include_dirs:
            dp = ROOT / d
            if not dp.is_dir():
                continue
            for p in sorted(dp.rglob("*")):
                if not p.is_file():
                    continue
                if any(part in skip_parts for part in p.parts):
                    continue
                if p.suffix.lower() in skip_exts:
                    continue
                zf.write(p, p.relative_to(ROOT).as_posix())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SRC_TEX.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)

    # Copy TeX sources into submission_genome_biology/source_tex/
    for fname in ["main.tex", "supplementary.tex", "references.bib", "v2_results.tex", "v3_prostate_results.tex"]:
        shutil.copy2(ROOT / "manuscript" / fname, SRC_TEX / fname)

    # Copy all referenced figures (PDF + PNG) into submission_genome_biology/figures/
    main_figs = [
        ("fig1_method_overview", "Figure1_Method_Overview"),
        ("fig2_v3_simulations", "Figure2_Simulations_DESpace2_Scaling"),
        ("fig3_v3_luad_progression", "Figure3_LUAD_Progression"),
        ("fig4_v3_prostate_adt", "Figure4_Prostate_ADT"),
        ("fig5_v3_crossplatform", "Figure5_CrossPlatform_Scalability"),
    ]
    supp_figs = [
        "figs1_nugget_debiasing",
        "figs2_v2_benchmarks",
        "figs3_luad_validation",
        "fig3_ad_visium",
        "fig4_xenium_tnbc",
        "fig5_stereoseq_regeneration",
    ]
    for src_stem, pub_stem in main_figs:
        for ext in (".pdf", ".png"):
            src = ROOT / "figures" / f"{src_stem}{ext}"
            if src.is_file():
                shutil.copy2(src, FIG_OUT / f"{src_stem}{ext}")
                shutil.copy2(src, FIG_OUT / f"{pub_stem}{ext}")
    for src_stem in supp_figs:
        for ext in (".pdf", ".png"):
            src = ROOT / "figures" / f"{src_stem}{ext}"
            if src.is_file():
                shutil.copy2(src, FIG_OUT / f"{src_stem}{ext}")

    # Write Cover Letter TeX
    cl_tex = SRC_TEX / "Cover_Letter_GenomeBiology.tex"
    cl_tex.write_text(COVER_LETTER_TEX, encoding="utf-8")

    # Compile all three PDFs directly from source_tex (which resolves ../figures/* cleanly!)
    m_stat = compile_tex(SRC_TEX / "main.tex", run_bib=True)
    s_stat = compile_tex(SRC_TEX / "supplementary.tex", run_bib=False)
    c_stat = compile_tex(cl_tex, run_bib=False)

    shutil.copy2(SRC_TEX / "main.pdf", OUT / "PhysWave_GenomeBiology_Manuscript.pdf")
    shutil.copy2(SRC_TEX / "supplementary.pdf", OUT / "PhysWave_GenomeBiology_Supplementary_Information.pdf")
    shutil.copy2(SRC_TEX / "Cover_Letter_GenomeBiology.pdf", OUT / "Cover_Letter_GenomeBiology.pdf")

    # Also update manuscript/main.pdf and manuscript/supplementary.pdf
    shutil.copy2(SRC_TEX / "main.pdf", ROOT / "manuscript" / "main.pdf")
    shutil.copy2(SRC_TEX / "supplementary.pdf", ROOT / "manuscript" / "supplementary.pdf")

    zip_path = OUT / "PhysWave_Supplemental_Code_v0.3.0.zip"
    build_code_zip(zip_path)

    print(f"MAIN_GB:  pages={m_stat['pages']}, errs={m_stat['errs']}, undef={m_stat['undef']}, overfull={m_stat['overfull']}")
    print(f"SUPP_GB:  pages={s_stat['pages']}, errs={s_stat['errs']}, undef={s_stat['undef']}, overfull={s_stat['overfull']}")
    print(f"COVER_GB: pages={c_stat['pages']}, errs={c_stat['errs']}, undef={c_stat['undef']}, overfull={c_stat['overfull']}")
    print(f"CODE_ZIP: {zip_path.name} ({zip_path.stat().st_size / 1024:.1f} KB)")
    if m_stat["errs"] or s_stat["errs"] or c_stat["errs"] or m_stat["undef"] or s_stat["undef"] or m_stat["overfull"] or s_stat["overfull"] or c_stat["overfull"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
