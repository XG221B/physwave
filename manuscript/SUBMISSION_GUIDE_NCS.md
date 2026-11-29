# Submission Preparation Checklist — *Nature Computational Science* (Primary Target #1)

The bundle below records the submitted version. The local revision has six main figures, four supplementary figures and eight supplementary tables. The current Article limits are 150 words for the abstract, 3,500 for the main text and six main display items. [Journal article specifications](https://www.nature.com/natcomputsci/content)

## Target Profile
- **Journal**: *Nature Computational Science* (Nature Portfolio / Springer Nature — CAS Tier 1 Top, JCR Q1)
- **Publishing Route**: **Traditional Subscription ($0 APC)** — hybrid journal, zero fee for independent researchers.
- *Genome Research* lists a US$1,500 publication service charge and a separate optional immediate open-access charge. [Publisher fees and waivers](https://genome.cshlp.org/publication_fees)

## Exact Formatting Specifications (*Nature Computational Science* Article)
1. **Title**: Concise, no punctuation/acronyms unless standard (≤ 15 words / ~110 characters).
2. **Abstract**: **≤ 150 words** (per official *Nature Computational Science* Article guidelines), single unstructured paragraph, broad computational science audience, no references.
3. **Introduction**: **Untitled** opening section immediately following the Abstract (no `\section*{Introduction}` heading).
4. **Main Text**: **~3,000–3,500 words** (Introduction + Results + Discussion; excluding Abstract, Methods, References, Figure Legends).
5. **Display Items**: **Up to 6 main figures/tables combined** (6 main figures; benchmark tables in Supplementary Information).
6. **Methods**: Detailed mathematical & algorithmic Methods placed **after Discussion** (full equations, complexity, data preprocessing, baseline protocols).
7. **References**: Nature-style **superscript numeric citations** (`1,2`, `3–5`) ordered by appearance (`unsrtnat`).
8. **Mandatory Nature Portfolio Declarations**:
   - **Data Availability** (exact public accessions: GEO `GSE220442`, `GSE348499`, `GSE346380`; CNGB STOmicsDB `STDS0000056`)
   - **Code Availability** (GitHub + Zenodo permanent DOI upon release + standalone MIT `LICENSE` + containerized reproduction capsule)
   - **Acknowledgments & Funding** (self-funded independent research + transparent Generative AI disclosure)
   - **Author Contributions** & **Competing Interests**
9. **Final Submission Bundle (`D:\physwave_paper\submission_ncs\`)**:
   - `PhysWave_NCS_Manuscript.pdf` (double-spaced, line-numbered, embedded vector figures, compiled via TeX Live 2026) + `source_tex/` (`main.tex`, `supplementary.tex`, `references.bib`)
   - `PhysWave_NCS_Supplementary_Information.pdf` (Supplementary Figure S1, Supplementary Tables S1–S4)
   - `figures/` standalone 300-DPI PNG + editable vector PDF/SVG source files
   - `Cover_Letter_NCS.pdf` & `.tex` (interdisciplinary pitch + suggested reviewers + independent author note)
   - `Nature_Code_Submission_Checklist.md` & `Nature_Reporting_Summary_Draft.md` (pre-filled for portal upload)
   - `CodeOcean_Capsule_Ready/` (`Dockerfile` + pinned `requirements.txt` + `run_reproduce.sh`)
   - `bioRxiv_Preprint_Metadata.md` (for optional priority preprint prior to NCS submission)
