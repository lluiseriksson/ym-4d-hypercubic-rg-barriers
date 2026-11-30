# Four-Pillar Weak-Coupling RG Barriers & Spectral-Gap Preservation for 4D Hypercubic Lattice Yang–Mills Theory

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden)  
**Companion Paper:** [`lluiseriksson/ym-multiscale-rg-gap`](https://github.com/lluiseriksson/ym-multiscale-rg-gap)  
**Hub Integration:** [`lluiseriksson/frontier-knowledge-hub`](https://github.com/lluiseriksson/frontier-knowledge-hub) (Contribution #26)

---

## Overview

This repository contains the complete formal Lean 4.36.0 proofs, AST-pure zero-float exact $\mathbb{Z}/\mathbb{Q}$ SHA-256 certificate suite, adversarial numerical `pytest` suite, and compiled Tectonic PDF manuscript for a four-pillar mathematical synthesis attacking the remaining structural walls of 4D hypercubic weak-coupling $\mathrm{SU}(N)$ lattice Yang–Mills theory:

1. **Pillar I — Small-Field Block-Spin RG, Riccati–Thompson–Basel Closure, & Connes–Kreimer Antipode $O(g^4)$ Cancellation:**
   - Exact Hodge–Woodbury spanning-tree spectral floor on 4D $B_2 = \{0,1\}^4$ ($17/24$ cubic-free plaquettes; $\mathbb{Q}$-$LDL^\top$ certified $\frac{1}{4} I_{17} \preceq \frac{258}{1000} I_{17} \preceq H_T \preceq \frac{15}{2} I_{17}$, $\operatorname{Tr}(H_T^{-1}) = \frac{179}{12}$).
   - Non-commutative parity-harmonic Schur identity $H_+ ! H_- = M_0 - D M_0^{-1} D$ with exact $O(g^4)$ geometric-mean distortion $\kappa(S_2, H_+ \# H_-) = \sqrt{1 + \frac{\eta^4}{4(1-\eta^2)}}$ and 1-loop free-energy cancellation.
   - Uniform-in-$K$ cumulative Riccati–Thompson–Basel closure with quadratic amplification $\frac{\sqrt{1+\gamma_{\max}}+1}{2}$ (strictly improving Lee–Lim $1+\gamma_{\max}$).
   - Constructive Connes–Kreimer Hopf algebra (M1–M3) and Weighted Antipode-Truncation Theorem $(\phi_{\le m}\circ S)*\phi \equiv 0$ on all nonempty forests of weight $\le m$ (audited exhaustively on 57 weighted trees).

2. **Pillar II — All-$\mathrm{SU}(N)$ Covariant Frustration Gap & 4D Weak-Coupling Large-Field Peierls Suppression:**
   - Exact block-diagonal $S(\mathrm{U}(k)\times\mathrm{U}(N-k))$ kernel obstruction for $N \ge 3$ and unistochastic mixing-graph criterion $\lambda_{\min}(F) > 0 \iff \lambda_2(L_{\mathrm{mix}}) > 0$.
   - Unimprovably sharp Operator–Schur sandwich attaining exact `1.000000` equality on $\mathrm{SU}(2)$, Weyl–Heisenberg $\mathrm{SU}(3)$ ($\lambda_{\min}=3$), and Clock–Hadamard $\mathrm{SU}(4)$ ($3-\sqrt{5}$), plus $\mathrm{SU}(3)$ Kirchhoff Matrix–Tree floor $\frac{3\tau}{S}$ and **$1/8$ doubling** of the 4D volume-uniform covariant spectral gap floor via $K_4$ one-factorization.
   - Unconditional 4D non-Abelian Bianchi $\frac{9}{5}$-star action barrier, minimal Bianchi-closed defect sizes $|\Gamma| \ge 6, 10$, inductive Haar plaquette-peeling ($N_{\mathrm{indep}} = (d-1)(L^d-1)$), and exact 4D weak-coupling large-field Peierls suppression ($C_4(\mathrm{SU}(2)) < 5$, $C_4(\mathrm{SU}(3)) < 16$).

3. **Pillar III — Beyond Global LSI: All-$N$ Wilson Trichotomy, SUSY–Darboux/Barta Staple Gaps, Pure-Linear-Area $\chi^2$-SDPI, & Universal $W_1$-Dobrushin Wall $= 3$:**
   - Complete all-$N$ single-plaquette Wilson trichotomy ($N \in \{2,3\}$ vs. $N = 4$ vs. $N \ge 5$, where center elements are strict local minima separated by $\Delta V_N = \cos\frac{2\pi}{N} - \frac{N-2}{N}\cos\frac{\pi}{N-2} > 0$, forcing exponential $C_{\mathrm{P}}, C_{\mathrm{LS}}$ blowup for every $N \ge 5$).
   - Global all-$\kappa$ $\mathrm{SU}(2)$ staple gap $\lambda_1(\nu_\kappa) \ge \max(\frac{3}{2}, \frac{1}{4}\kappa)$ via SUSY–Darboux/Barta, contrasted with single-link antipodal $C_{\mathrm{LS}}/C_{\mathrm{P}} = \Omega(\kappa)$ separation and the universal single-link $W_1$-Dobrushin wall $= 3$ ($x_* \in [1.44, 1.45]$).
   - Pure-linear-area ($n = 10\beta$, zero $\log\beta$, zero Holley–Stroock) prior-free global $\chi^2$-SDPI ($\eta_{\chi^2} < \frac{1}{50}$), Birkhoff–Sinkhorn ($\tau < \frac{1}{4}$), Christoffel–Super-Poincaré ($\Lambda_{V_{\mathbb{Z}_2}} = 2$), and linear Law-of-Total-Variance RG relaxation.

4. **Pillar IV — 4D $O_h \to \mathrm{SO}(4)$ Conservation Law, OS+Diagonal-RP Stencil Triangle $\mathcal{T}_{\mathrm{OS+diag}}$, All-$\mathrm{SU}(N)$ Lüscher–Weisz Obstruction, & Amplitude-Free OS Continuum Mass-Gap Persistence:**
   - Exact nearest-slice conservation law $4\beta_4 - 10\alpha_4 + \beta_6 \equiv -4$ on $\{-1,0,1\}^4$ and zero-axiom SOS + 17-term sorted polynomial certificates for $|H_6(p)| \le |p|^6/16$.
   - Reflection-positive + diagonal-RP $O(a^2)$-isotropic triangle $\mathcal{T}_{\mathrm{OS+diag}}$ whose vertex $v_1 = (\frac{1}{4},\frac{1}{2},\frac{1}{4},0)$ beats Symanzik $c_1=-1/12$ by $\frac{88}{13} \approx 6.77\times$ in $L^\infty$ and $7.58\times$ in RMS while preserving exact 1-step Link-RP ($T \succeq 0$) and diagonal-plane RP (pure $D_4$ beats Symanzik by $11\times$ in $L^\infty$ and $\sqrt{71} \approx 8.43\times$ in RMS).
   - 6-line all-$\mathrm{SU}(N)$ Lüscher–Weisz temporal-rectangle RP obstruction, exact RP-preserving RG pushforward theorem, and amplitude-free OS continuum mass-gap survival with $>300\times$ tighter quadratic Chebyshev–Christoffel sub-gap exclusion.

---

## Reproducing Full Verification

```powershell
# 1. Lean 4.36.0 formal kernel (24/24 theorems, 0 sorry, 0 warnings, 0 Classical.choice)
lean -DwarningAsError=true lean/YM4DHypercubicRG.lean

# 2. AST-pure zero-float exact Z/Q verifier (8/8 SHA-256 certs, master_sha256=ea9542f25044cda6)
python src/verify_ym_4d_hypercubic_rg.py

# 3. Adversarial numerical & SU(2)/SU(3)/SU(4) test suite (15/15 PASS)
pytest -v tests/test_ym_4d_hypercubic_rg.py

# 4. Compile manuscript PDF with Tectonic
tectonic paper/main.tex
```

## Epistemic Honesty Statement

None of the theorems in this repository claims a proof of the 4D continuum Yang–Mills existence and mass-gap Clay Millennium Problem. Section 6 of `paper/main.pdf` specifies the exact boundary between what is unconditionally proved and certified here and what remains open on $\mathbb{Z}^4$.

## License

MIT License (code, verifiers, Lean 4 formalizations) / CC-BY-4.0 (manuscript).
