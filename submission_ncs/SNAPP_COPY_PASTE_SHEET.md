# *Nature Computational Science* (SNAPP) 一键复制粘贴填表清单

打开 `https://www.nature.com/natcomputsci/` → 点 **Submit manuscript**（SNAPP 系统）→ 逐项复制粘贴下方内容即可。

---

## 1. 基本稿件信息
- **Article Type**: `Article`
- **Publishing Route（出版路线，务必选免费订阅！）**: **`Traditional Subscription ($0 APC)`**（不要选 Open Access）
- **Title**:
```
Alignment-free multi-scale inference of differential spatial remodeling in tissue cohorts
```
- **Abstract**（148 词，严格 ≤ 150 词上限）:
```
Spatial transcriptomics is shifting from single slides to multi-patient cohorts, yet testing whether expression architecture reorganizes across unaligned, heterogeneous tissues remains challenging. Existing tools analyze single slides, require coordinate registration or cross-sample clustering, or test only mean expression. Here we present PhysWave, an alignment-free, clustering-free framework for patient-replicated inference of multi-scale differential spatial remodeling. PhysWave builds a finite-volume diffusion operator calibrated in inverse squared micrometres, evaluates wavelength-indexed bandpass wavelets via a shared Chebyshev recurrence without eigendecomposition, and projects filtered fields orthogonally onto composition bases within each band. Spectral high-frequency nugget debiasing mitigates negative-binomial mean–variance confounding without extra sparse products, alongside analytic permutation moments and biological boundary contrasts. Across 7,800 simulated cohorts and four platforms (789,732 input cells and spots), PhysWave achieves near-nominal 5% patient-level calibration in simulation, reveals a scale–composition trend, uncovers remodeling beyond mean shifts, and peaks under 0.88 GiB RAM across the three single-cell PhysWave runs.
```
- **Keywords**（选 5–6 个）:
```
spatial transcriptomics; spectral graph wavelets; multi-patient cohorts; composition deconfounding; statistical inference; computational biology
```

---

## 2. 作者信息（Corresponding Author）
- **First Name**: `Chaohao`
- **Last Name**: `Liu`
- **Email**: `chaohao221@163.com`
- **ORCID**: `0009-0003-4341-2494`
- **Affiliation / Institution**: `Independent Researcher`
- **City / Country**: `Suzhou, China`

---

## 3. 上传文件（全部位于 `D:\physwave_paper\submission_ncs\`）
1. **Manuscript（主文 PDF）**: `D:\physwave_paper\submission_ncs\PhysWave_NCS_Manuscript.pdf`
2. **Supplementary Information（补充材料 PDF）**: `D:\physwave_paper\submission_ncs\PhysWave_NCS_Supplementary_Information.pdf`
3. **Cover Letter（投稿信 PDF）**: `D:\physwave_paper\submission_ncs\Cover_Letter_NCS.pdf`
4. **Code / Related Manuscript File（若系统提供上传口）**: `D:\physwave_paper\submission_ncs\PhysWave_Code_and_Capsule_v0.1.0.zip`

---

## 4. 必填声明（直接复制粘贴）
- **Data Availability Statement**:
```
All analyzed spatial transcriptomics datasets are publicly available under original repository accessions: GSE220442 (NCBI GEO, human AD Visium), GSE348499 (NCBI GEO, human TNBC Xenium 5K), STDS0000056 / CNP0002068 (CNGB STOmicsDB, axolotl Stereo-seq), and GSE346380 (NCBI GEO, human lung CosMx SMI). Exact downloaded URLs, byte counts, and SHA256 checksums are archived in results/dataset_manifest.json in the public repository, and all derived summary statistics supporting Figures 1–6 and Supplementary Tables 1–4 are provided in results/*.json.
```
- **Code Availability Statement**:
```
The open-source Python package PhysWave (v0.1.0, MIT license), 65-test verification suite, simulation and real-cohort reproduction scripts, figure generators, zero-dependency companion web explorer (frontend/index.html), and containerized reproduction capsule (Dockerfile, requirements.txt, and run_reproduce.sh) are publicly available at https://github.com/XG221B/physwave (release v0.1.0), with permanent Zenodo DOI archival upon publication.
```
- **Funding**:
```
This research received no external grant funding and was conducted independently.
```
- **Competing Interests**:
```
The author declares no competing interests.
```
- **Author Contributions**:
```
Chaohao Liu conceived the study, directed the methodological design and empirical benchmarks, verified all code, statistical analyses, and public data provenance, and wrote and approved the manuscript.
```
- **AI / Large Language Model Use Disclosure**:
```
Artificial intelligence coding and writing assistants were utilized during software implementation, automated test generation, and language editing under full human direction; all mathematical formulations, statistical outputs, dataset checksums, and bibliographic records were checked against deterministic scripts and Crossref/JSTOR metadata prior to submission.
```

---

## 5. 推荐审稿人（Suggested Reviewers — 在 SNAPP 输入姓名和单位即可自动检索）
1. **Xiang Zhou** — University of Michigan — Expert in spatial transcriptomics statistics (SPARK / SPARK-X / Celina)
2. **Jean Fan** — Johns Hopkins University — Expert in spatial transcriptomics comparison & statistical methods (STcompare)
3. **Mark D. Robinson** — University of Zurich — Expert in multi-sample differential spatial & transcriptomics testing (DESpace / DESpace2 / edgeR)
4. **Stephanie C. Hicks** — Johns Hopkins Bloomberg School of Public Health — Expert in scalable spatial transcriptomics modeling (nnSVG / spatialLIBD)
