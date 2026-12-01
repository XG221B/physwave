# *Genome Research* Submission Portal Cheatsheet (`submit.genome.org`)

> All ready-to-upload files are compiled and verified in `E:\各种论文抽卡\PhysWave_NCS\submission_genome_research\`.

---

## 1. Files to Upload on `submit.genome.org`
1. **Manuscript (Main Text + Figures embedded)**:
   - `submission_genome_research/PhysWave_GenomeResearch_Manuscript.pdf`
   - *(If LaTeX source is requested at initial or revision stage: `submission_genome_research/source_tex/main_gr.tex`, `v2_results.tex`, `references.bib`)*
2. **Supplemental Material (Supplemental Figures S1–S4 + Supplemental Tables S1–S8)**:
   - `submission_genome_research/PhysWave_GenomeResearch_Supplemental_Material.pdf`
3. **Cover Letter**:
   - `submission_genome_research/Cover_Letter_GenomeResearch.pdf`
4. **Supplemental Code Archive**:
   - `submission_genome_research/PhysWave_Supplemental_Code_v0.2.0.zip`
5. **Standalone High-Resolution Figures (if portal requests individual figure files)**:
   - `submission_genome_research/figures/fig1_method_overview.pdf` through `fig6_luad_progression.pdf` (`.png` 300 DPI copies also included)

---

## 2. Copy-Paste Portal Metadata Fields
- **Article Type**: `Method`
- **Full Title**:
  `Alignment-free multi-scale inference of differential spatial remodeling in tissue cohorts`
- **Running Title** (40 / 50 chars):
  `PhysWave: multi-scale spatial remodeling`
- **Keywords** (5):
  `spatial transcriptomics; spectral graph wavelets; cohort inference; composition adjustment; lung adenocarcinoma`
- **Author & Affiliation**:
  - Name: `Chaohao Liu` (Sole & Corresponding Author)
  - Affiliation: `Independent Researcher, Suzhou, China`
  - ORCID: `0009-0003-4341-2494`
  - Email: `chaohao221@163.com`
- **Abstract** (144 / 250 words — paste verbatim):
  > PhysWave tests whether expression patterns in unaligned tissue sections differ between patient groups at specified physical wavelengths. It uses spectral wavelets to measure spatial band energy after adjustment for a supplied tissue-composition basis. A high-frequency correction reduced false calls under simulated mean shifts. In matched count simulations, detection depended on the spatial pattern and the domains supplied to the comparator. Across five primary datasets from four technologies, the measured composition share increased with wavelength. An across-wavelength test identified 13 of 2,021 genes in 20 paired lung adenocarcinoma patients. Fixed-size sampling gave a smaller point estimate for the POSTN scale contrast, with uncertainty in the difference. Differences in stage, pairing and collection site limited independent validation. In breast cancer, analysis of 3.25 million cells from 44 patients used 0.984 GiB peak memory. Adding spatial features to mean expression showed no gain in treatment-response prediction.
- **Funding**: `This research received no external grant funding (self-funded independent research).`
- **Competing Interests**: `The author declares no competing interests.`
- **AI Assistance Disclosure**: Included transparently in Acknowledgments.
- **Publication Fee Note**: *Genome Research* lists a US$1,500 publication service charge upon acceptance (not at submission); the Cover Letter includes a polite waiver inquiry for unfunded independent research.

---

## 3. Suggested Reviewers (5 Non-Conflicted Experts)
1. **Stephanie C. Hicks** — Johns Hopkins Bloomberg School of Public Health (`shicks19@jhu.edu`) — spatial transcriptomics statistics (`nnSVG`)
2. **Mark D. Robinson** — University of Zurich (`mark.robinson@mls.uzh.ch`) — multi-sample spatial DE (`DESpace`/`DESpace2`)
3. **Xiang Zhou** — University of Michigan (`xzhousph@umich.edu`) — spatial count modeling (`SPARK`/`SPARK-X`)
4. **Mingyao Li** — University of Pennsylvania (`mingyao@pennmedicine.upenn.edu`) — spatial tissue architecture
5. **Raphael Gottardo** — Lausanne University Hospital / UNIL (`raphael.gottardo@chuv.ch`) — single-cell & Xenium spatial genomics

---

## 4. Recommended GitHub Sync Right Before Clicking Submit
Keep `v0.1.0` tag intact as historical provenance, and publish `v0.2.0` from `v2-upgrade` so reviewers visiting `https://github.com/XG221B/physwave` see the exact code matching this manuscript:
```powershell
git tag -a v0.2.0 -m "PhysWave v0.2.0 (Genome Research submission)"
git push origin v2-upgrade --tags
```
*(Or merge `v2-upgrade` into `main` deliberately when ready to make `v0.2.0` the default GitHub branch.)*
