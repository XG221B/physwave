# *Genome Biology* (Method Article) Submission Checklist & Copy-Paste Sheet

## 1. Portal & Article Metadata
- **Journal**: *Genome Biology* (BMC / Springer Nature)
- **Article Type**: `Method`
- **Title**: `Alignment-free multi-scale inference of differential spatial remodeling in tissue cohorts`
- **Corresponding Author**: Chaohao Liu (`Independent Researcher, Suzhou, China`; ORCID: `0009-0003-4341-2494`; email: `chaohao221@163.com`)
- **Keywords**: `spatial transcriptomics`, `spectral graph wavelets`, `cohort inference`, `composition deconfounding`, `lung adenocarcinoma`, `prostate cancer`
- **Funding**: `This research was conducted without external grant funding.`
- **Competing Interests**: `The author declares no competing interests.`
- **APC Waiver Note (IMPORTANT — request at submission)**: Select **Discretionary APC Waiver** during submission if applicable (independent unfunded researcher; note already included in `Cover_Letter_GenomeBiology.pdf`).

## 2. Files to Upload (`submission_genome_biology/`)
1. **Main Manuscript**: `PhysWave_GenomeBiology_Manuscript.pdf` (24 pages, 5 Main Figures embedded; 0 TeX errors, 0 overfull hboxes)
2. **Cover Letter**: `Cover_Letter_GenomeBiology.pdf`
3. **Standalone Main Figures** (BMC/Springer Nature requires separate figure uploads; both PDF and high-res PNG provided in `submission_genome_biology/figures/`):
   - `Figure1_Method_Overview.pdf`
   - `Figure2_Simulations_DESpace2_Scaling.pdf`
   - `Figure3_LUAD_Progression.pdf`
   - `Figure4_Prostate_ADT.pdf`
   - `Figure5_CrossPlatform_Scalability.pdf`
4. **Supplementary Information**: `PhysWave_GenomeBiology_Supplementary_Information.pdf` (12 pages, Supplementary Figures S1–S6, Supplementary Tables S1–S9)
5. **Supplemental Code Archive**: `PhysWave_Supplemental_Code_v0.3.0.zip` (and GitHub repository `https://github.com/XG221B/physwave`, MIT License)

## 3. Abstract (99 words — *Genome Biology* Method ≤ 100-word limit, Copy-Paste Ready)
> PhysWave performs alignment-free, multi-scale spatial remodeling inference across unaligned patient cohorts using physical-unit finite-volume spectral wavelets, exact band-space composition projection, and zero-overhead high-frequency count debiasing. Across 9,600+ simulated cohorts, PhysWave reduces mean-shift false calls from 95.1% to 5.1% and composition-shift calls from 63.0% (DESpace2) to 4.8%, outperforms DESpace2 on fine-scale and boundary remodeling, and runs 11.7× faster than nnSVG. Across 3.97 million cells and spots from six cohorts (four technologies), PhysWave reveals millimeter-scale remodeling in paired lung adenocarcinoma (20 patients) and androgen-deprived prostate cancer (39 patients, where shared-domain testing yields zero hits), scaling to 3.25M cells in 0.984 GiB RAM.
