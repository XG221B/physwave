# PhysWave Backend & Mathematical Specification (v1.0)

This specification is the authoritative engineering contract for `src/physwave/`.

## 0. Primary Estimand & Guarantees
The primary estimand is **the between-group difference in patient-level spatial band energy at a prespecified physical wavelength, after accounting for a prespecified cell-composition model**. Each patient contributes one independent replicate. Local coordinates establish distances within a section; patients never share a coordinate system and locations are never matched across patients.

## 1. Physical Diffusion Operator & Bandpass Wavelets
- **Finite-volume mesh** on section $j$ with node areas $a_i > 0$, shared tissue face lengths $b_{ik}$, and center-to-center physical distances $d_{ik}$:
  $$w_{ik} = \frac{b_{ik}}{d_{ik}}, \quad M = \operatorname{diag}(a_i), \quad S = \operatorname{diag}(W\mathbf{1}) - W, \quad L = M^{-1/2} S M^{-1/2}.$$
  - Regular masked square grid (reference implementation, pitch $h$, $w_{ik}=1$, $a_i=h^2$, $L = h^{-2} S_{\text{grid}}$) AND clipped Voronoi finite-volume mesh support for irregular sampling where coverage is known.
  - No-flux boundary conditions across external boundaries, luminal holes, and acquisition gaps. Preserve disconnected components.
  - $L$ has physical units $\mu\mathrm{m}^{-2}$ (or spacing$^{-2}$ if only spot spacing is known, kept in separate stratum).
- **Wavelength-parameterized bandpass filter**:
  For prespecified physical wavelength $\ell_m$:
  $$t_m = \left(\frac{\ell_m}{2\pi}\right)^2, \qquad h_m(\lambda) = e\, t_m \lambda e^{-t_m \lambda}.$$
  With total tissue area $A_\Omega = \sum_i a_i$:
  $$F_m = A_\Omega^{-1/2} h_m(L) M^{1/2}, \qquad E_m(y) = \|F_m y\|^2.$$
  Since $S\mathbf{1}=0$, $F_m\mathbf{1}=0$ on every connected component.
- **Chebyshev polynomial approximation** (zero eigendecomposition):
  - Certified upper bound $\Lambda \ge \lambda_{\max}(L)$ via Gershgorin (max absolute row sum of $L$).
  - Map $\widetilde{L} = (2/\Lambda) L - I$.
  - Shared recurrence across scales: $V_0 = X$, $V_1 = \widetilde{L} X$, $V_{k+1} = 2\widetilde{L} V_k - V_{k-1}$.
  - Fit Chebyshev coefficients for $h_m$ on $[0, \Lambda]$ via Chebyshev-Gauss nodes / DCT, **enforce $p_m(0) = 0$** (subtract $p_m(0)$ from $c_0$), and verify sup-norm approximation error on $[0, \Lambda]$ *after* the correction.
  - **CRITICAL**: Use the exact same polynomial $p_m$ for observed statistics AND analytic null moments!
  - Handle $\Lambda = 0$ cleanly (`not_estimable`).
  - Scale eligibility checks: lower limit (nyquist / pitch & footprint attenuation), upper limit (connected-component extent), and physical unit tracking.

## 2. Exact Band-Space Composition Decomposition
- Let $C \in \mathbb{R}^{n \times p}$ be the composition matrix (one-hot for discrete single-cell types, simplex proportions on linear scale for spot-level data).
- At band $m$, compute orthonormal basis $U_m$ for $\operatorname{col}(F_m C)$ using rank-revealing SVD with explicit tolerance (`rcond`), storing numerical rank. If rank is 0, set $E_m^{\mathrm{comp}} = 0$ and $U_m$ empty.
- Let $v = F_m y$ and $P_m = U_m U_m^\top$. Then:
  $$E_m^{\mathrm{comp}} = \|U_m^\top v\|^2, \quad E_m^{\mathrm{adj}} = \|v - U_m (U_m^\top v)\|^2, \quad E_m^{\mathrm{tot}} = \|v\|^2 = E_m^{\mathrm{comp}} + E_m^{\mathrm{adj}}.$$
- Exact algebraic guarantee: $E_m^{\mathrm{adj}}(y + C\beta) = E_m^{\mathrm{adj}}(y)$ for all $\beta$ (up to float64 rounding).
- Store additive decomposition in raw energy units (never add separately standardized $Z$-scores).

## 3. Analytic Finite-Population Permutation Calibration
All energies are symmetric zero-row-sum quadratic forms $Q = y^\top B y$ where:
$$B_{\mathrm{tot}} = F^\top F, \qquad V = F^\top U_m, \qquad B_{\mathrm{comp}} = V V^\top, \qquad B_{\mathrm{adj}} = B_{\mathrm{tot}} - V V^\top.$$
Note: $F$ is NOT symmetric when $M \ne c I$! $F = A_\Omega^{-1/2} p_m(L) M^{1/2}$, so $F^\top = A_\Omega^{-1/2} M^{1/2} p_m(L)$ (since $L$ and $p_m(L)$ are symmetric!). Keep this exact transpose everywhere!

### Global spatial permutation moments (exact, zero Gaussian assumption)
For centered vector $x_i = y_i - \bar{y}$:
$$S_2 = \sum_i x_i^2, \quad S_4 = \sum_i x_i^4, \quad T = \operatorname{tr}(B), \quad H = \operatorname{tr}(B^2), \quad D = \sum_i B_{ii}^2, \quad A = T^2 + 2H.$$
For $n \ge 4$, with falling factorials $(n)_k = n(n-1)\cdots(n-k+1)$:
$$a = \frac{S_4}{n}, \quad b = -\frac{S_4}{(n)_2}, \quad c = \frac{S_2^2 - S_4}{(n)_2}, \quad d = \frac{2 S_4 - S_2^2}{(n)_3}, \quad e = \frac{3 S_2^2 - 6 S_4}{(n)_4}.$$
$$\mu_\pi = \frac{S_2 T}{n-1}, \qquad \mathbb{E}_\pi[Q^2] = A(c - 2d + e) + D(a - 4b - 3c + 12d - 6e), \qquad \sigma_\pi^2 = \mathbb{E}_\pi[Q^2] - \mu_\pi^2.$$
- For $n < 4$, enumerate all $n!$ permutations directly.
- Return `not_estimable` if feature is constant, band is empty, or $\sigma_\pi^2 \le 0$ within numerical tol; raise/flag materially negative variance.
- All moment reductions in `float64`.

### Within-stratum (discrete cell-type) permutation moments
When discrete stratum indicators are included in $C$ (so $B_{\mathrm{adj}}$ has zero row and column sums inside every stratum block $B_{tu}$):
Let $S_{2t}$ be the within-stratum centered sum of squares, $v_t = S_{2t}/(n_t - 1)$ (0 for singletons):
$$\mathbb{E}_\pi[Q] = \sum_t v_t \operatorname{tr}(B_{tt}), \qquad \operatorname{Var}_\pi[Q] = \sum_t \operatorname{Var}_\pi(Q_{tt}) + 4 \sum_{t < u} v_t v_u \|B_{tu}\|_F^2.$$

### Continuous spot proportion modes
1. **Sparsity-preserving residual permutation reference**: $r = (I - C C^+) y$ (including intercept if needed), $Q = r^\top B_{\mathrm{adj}} r$ with global permutation moments on $r$ (exact invariance to $y \mapsto y + C\beta$).
2. **Spherical Gaussian subspace reference**: $q = n - \operatorname{rank}(C)$, $\mathbb{E}[Q \mid \|r\|] = \|r\|^2 T / q$, $\operatorname{Var}[Q \mid \|r\|] = \frac{2\|r\|^4}{q(q+2)}(H - T^2/q)$.

### Fast exact trace preprocessing (no dense $n \times n$ matrix!)
- Compute $(T_{\mathrm{tot}}, H_{\mathrm{tot}}, \operatorname{diag}(B_{\mathrm{tot}}))$ via distance-4K graph coloring (for regular grids, exact periodic residue coloring; for general graphs, greedy distance coloring or exact probing, with optional Hutchinson/Hutch++ stochastic estimator flagged as `approximate=True` for huge graphs when coloring count exceeds threshold).
- Apply exact low-rank composition corrections:
  $$\operatorname{tr}(B_{\mathrm{adj}}) = \operatorname{tr}(B_{\mathrm{tot}}) - \|V\|_F^2,$$
  $$\operatorname{tr}(B_{\mathrm{adj}}^2) = \operatorname{tr}(B_{\mathrm{tot}}^2) - 2\operatorname{tr}(V^\top B_{\mathrm{tot}} V) + \operatorname{tr}((V^\top V)^2),$$
  $$\operatorname{diag}(B_{\mathrm{adj}})_i = \operatorname{diag}(B_{\mathrm{tot}})_i - \sum_k V_{ik}^2.$$
- Poisson mean–variance debiased check (known exposure $e_i$, $z_i = Y_i / e_i$):
  $$Q_{\mathrm{corrected}} = z^\top B z - \sum_i B_{ii} \frac{Y_i}{e_i^2}.$$
- **Distribution-Free Spectral High-Frequency Nugget Debiasing (Primary Count Mode, default $p = 2$)**:
  To eliminate mean–variance confounding under arbitrary unknown Negative Binomial overdispersion $\phi_g$ without sacrificing composition invariance or requiring extra sparse matrix-vector products, evaluate a high-pass nugget polynomial $p_{\mathrm{nug}}(\lambda) = (\lambda / \Lambda)^p$ ($p=2$, sharing the exact same Chebyshev recurrence) and project onto the band-space composition orthogonal complement:
  $$\hat{\sigma}^2_{\mathrm{nug}}(y) = \frac{Q_{\mathrm{nug,adj}}(y)}{\operatorname{tr}(B_{\mathrm{nug,adj}})}, \qquad Q_{m,\mathrm{debiased}}(y) = Q_{m,\mathrm{adj}}(y) - \hat{\sigma}^2_{\mathrm{nug}}(y)\operatorname{tr}(B_{m,\mathrm{adj}}).$$
  This preserves exact invariance $Q_{m,\mathrm{debiased}}(y + C\beta) \equiv Q_{m,\mathrm{debiased}}(y)$, requires zero additional Laplacian matvecs, achieves ~43+ effective degrees of freedom at $p=2$, suppresses NB pure mean-shift false calls from 95.1% to 5.1%, and preserves 2.5× power over patient-level multi-radius Moran's I.

## 4. Patient-Replicated Inference & Boundary Anisotropy
- Primary effect-size endpoint: area-normalized adjusted energy $E_m^{\mathrm{adj}}$ or excess energy $Q - \mu_{\mathrm{ref}}$ (plus standardized $Z_\pi$ and fine-vs-coarse scale contrasts).
- Aggregate multiple sections per patient via equal eligible-section weights $\bar{Y}_{pgm} = \sum_j w_{pjm} Y_{pjgm}$ (primary) and area-weighted / nested linear mixed model (secondary).
- **Exact patient randomization test**: permute patient-level group labels (enumerating all $\binom{N}{N_1}$ assignments when small, or Monte Carlo +1 construction when large) for both scale-specific $|t_{gm}|$ and gene-level omnibus $T_g = \max_m |t_{gm}|$.
- **Empirical Bayes moderated linear model (limma/Smyth-style)** across genes within comparable endpoint families (scale × channel) for observational/covariate-adjusted cohorts, with BH-FDR & Holm multiplicity adjustment.
- **Dedicated boundary-vs-interior endpoint**: given independently annotated biological boundary collar $\partial$ and interior $\mathrm{int}$ (excluding acquisition edges), for $u = (I - P_m) F_m y$:
  $$D_{\partial, m} = \frac{A_\Omega}{A_\partial} \sum_{i \in \partial} u_i^2 - \frac{A_\Omega}{A_{\mathrm{int}}} \sum_{i \in \mathrm{int}} u_i^2.$$
  This is a zero-row-sum symmetric quadratic form $y^\top B_{\partial, m} y$ with $B_{\partial, m} = F_m^\top (I - P_m) W_\partial (I - P_m) F_m$, reusing the exact permutation moment engine!

## 5. Module Layout (`src/physwave/`)
1. `schema.py`: `AnnData` validation, patient/section IDs, physical units, exposures, masks, composition matrix validation.
2. `mesh.py`: regular masked grid & clipped Voronoi finite-volume mesh builders, mass $M$, stiffness $S$, diffusion $L$, connected components, boundary collar masks.
3. `scales.py`: wavelength-to-time mapping, Gershgorin $\Lambda$, Chebyshev polynomial fitting with $p_m(0)=0$ & verified sup-error, scale eligibility checks.
4. `filters.py`: streaming block Chebyshev recurrence (`scipy.sparse.csr_matrix`, float64 reductions).
5. `composition.py`: filtered composition basis $U_m$, rank-revealing SVD, orthogonal projections, low-rank factor $V = F_m^\top U_m$.
6. `moments.py`: exact distance-colored/dense-small geometry traces, low-rank composition trace corrections, global & within-stratum exact permutation moments, continuous-proportion reference modes, Poisson bias correction.
7. `cohort.py`: patient aggregation, nested LMM option, exact patient randomization test, Smyth Empirical Bayes variance moderation, fine-vs-coarse contrasts, Holm/BH multiplicity.
8. `pathways.py`: signed pathway spatial fields from external gene weights on common gene universe.
9. `simulate.py`: hierarchical continuous-tissue -> patient -> correlated serial sections -> NB/Poisson assay simulator (Strict Null + Pure Mean Shift + Pure Composition Shift + Micro-Scale Aggregation + Macro-to-Boundary Redistribution).
10. `benchmark.py`: calibration, power, composition leakage, scale/boundary localization, wall time & peak RAM benchmarking.
