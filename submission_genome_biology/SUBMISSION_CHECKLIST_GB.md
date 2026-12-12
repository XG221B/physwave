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

## 3. Abstract (Copy-Paste Ready)
> Comparing spatial gene expression across unaligned patient tissue sections is confounded by three systematic pitfalls: spot-level pseudo-replication, cell-type composition shifts masquerading as architectural remodeling, and count mean–variance coupling. Here we present PhysWave, an alignment-free framework that evaluates wavelength-indexed spectral wavelets on physical finite-volume tissue meshes, projects out a tissue-composition basis exactly within each spatial band, removes spatially white count noise via zero-extra-product high-frequency debiasing, and performs patient-replicated inference. Across more than 9,600 simulated cohorts, PhysWave reduces pure mean-shift false calls from 95.1% to 5.1% and composition-shift false architecture calls from 63.0% (DESpace2) to 4.8%, while substantially outperforming DESpace2 on fine-scale aggregation (30.5% vs. 1.5–5.3%) and boundary redistribution (48.3% vs. 1.3–8.0%) and running 11.7× faster than single-slide nnSVG. Across 3.97 million cells and spots from six cohorts and four spatial technologies, measured composition share rises monotonically with physical wavelength. In 20 paired lung adenocarcinoma patients (503,991 spots), PhysWave reveals millimeter-scale invasion remodeling (0, 6, and 69 discoveries at 250, 600, and 1,400 μm; 13 omnibus hits including mean-DE-invisible MX1 and ATF3). In 39 prostate cancer patients undergoing neoadjuvant androgen deprivation therapy (106,847 spots), PhysWave detects 7–44 omnibus and 14–59 macro-scale discoveries with 100% cross-hospital directional concordance where shared-domain interaction testing yields zero discoveries, and scales to 3.25 million Xenium cells from 44 patients in 0.984 GiB peak memory.
