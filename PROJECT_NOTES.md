> Historical project notes from the original local workspace. This repository
> contains source-only notebooks and selected figures. Original `results/` text
> summaries are archived under `saved_results/`; binary caches and embedded
> notebook outputs are not included. See [README.md](README.md) for setup and
> reproduction prerequisites. Runtime and validation claims below describe the
> original saved runs, not a fresh run of this export.

# Physics 212: typicality, ETH, and isolated dynamics

The experiments live in eighteen **executed Jupyter notebooks**, with physical
questions, mathematical definitions, computation, figures, and notes on the
saved results. This is a computational investigation, not a final-report draft.
Start with notebook 01a for the short twelve-spin Theorem 1 calculation.
Notebook 01b contains the current typicality paper figures through N=14 and
the epsilon scan of Theorem 1, shown as a cumulative probability lower bound.
Start with notebook 12 for the focused N=14 local ETH comparison: two central-spin
observables, one energy window, a seventeen-field sweep through h=3, and a
size sweep over N=6,8,10,12,14 at h=0.5.
Start with notebook 14 for the concise dynamics experiment on Srednicki's
dephasing claim; notebook 13 supplies its exploratory controls. Notebook 15
repeats the phase and energy-width comparisons with the complete fourteen-spin,
seventeen-field dynamics sweep through h=3, with individual figures at every field.
Notebook 16 tests the dephasing timescale across six local observables, four fields,
and three preparation widths, using 72 independently checked preparations. Notebook 11
contains the fourteen-field quench comparison, and notebook 10 supplies local
ETH and product-state experiments.

## Open the notebooks

From this project directory:

```bash
.venv/bin/jupyter lab notebooks
```

Choose the **Physics 212 (.venv)** kernel. Outputs are already embedded, so you
can read the results without rerunning. Use **Restart Kernel and Run All** to
reproduce a notebook independently. Setup and computation remain visible;
plotting inputs are collapsed by default and can be expanded in JupyterLab.
Each notebook works when launched from either the project or notebook directory.

| Notebook | Experiments |
|---|---|
| [01 · Canonical typicality](notebooks/01_canonical_typicality.ipynb) | Six-spin array walkthrough; complex Haar sampling; exact purity and distance bounds; bath size, subsystem size, shell width, and energy controls. |
| [01a · Theorem 1, twelve spins](notebooks/01a_theorem1_twelve_spins.ipynb) | One histogram; central two-spin system; every Theorem 1 quantity explicitly calculated; full-spectrum context table at h=0 and 0.5, also exported to CSV and LaTeX. |
| [01b · Typicality through fourteen spins and probability bounds](notebooks/01b_typicality_figures_and_bounds.ipynb) | N=14 distributions, N=6–14 size dependence, the Eq. (18) mean bound, and a scan of epsilon displayed as a cumulative guarantee and complementary upper-tail bound. |
| [02 · Eigenstate thermalization](notebooks/02_eigenstate_thermalization.ipynb) | Eigenstates versus Haar states; local observables; energy-dependent references; means, tails, and maxima; subsystem-size and finite-energy comparisons. |
| [03 · States prepared inside a shell](notebooks/03_shell_dynamics.ipynb) | Explicit atypical-state construction; exact spectral evolution; dephased versus microcanonical references; later time windows and equal-energy-probability control. |
| [04 · Physical quenches](notebooks/04_physical_quenches.ipynb) | Join disconnected half-chains or reverse every bond; actual final-energy distributions; dynamics, shell sensitivity, and time-grid checks. |
| [05 · Integrability sweep](notebooks/05_integrability_sweep.ipynb) | Nine fields at N=10,12; symmetry-resolved gap ratios, Haar typicality, eigenstate distances, and dephased-state predictions. |
| [06 · Equilibrium ensembles](notebooks/06_equilibrium_ensembles.ipynb) | Reduced microcanonical, reduced full canonical, and isolated-subsystem Gibbs states; energy-matched temperatures and a boundary-coupling control. |
| [07 · Spectral controls and off-diagonal ETH](notebooks/07_spectral_and_offdiagonal_eth.ipynb) | Matched energy windows; all integrable symmetry blocks; an independent free-fermion spectrum check; frequency-resolved local-observable matrix elements and size scaling. |
| [08 · Many-body localization](notebooks/08_many_body_localization.ipynb) | Two-spin resonance explanation; disordered XXZ chains at N=8,10,12 with 24 realizations; eigenstate/Haar comparisons, entanglement, and paired interacting/noninteracting quenches with exact finite-window imbalance averages. |
| [09 · Energy-level spacings](notebooks/09_ising_spectral_statistics.ipynb) | Fix J=1 and g=1.05; calculate spectra at fourteen h values from 0 to 1 for N=14; compare spacing histograms with the Poisson and Wigner curves in one figure. |
| [10 · Paper ETH and preparation controls](notebooks/10_paper_eth_and_quenches.ipynb) | N=12 local eigenstate observables, two product-state preparations with correct energy and symmetry references, and supplementary quenches of twelve eigenstates selected by energy rank. |
| [11 · Quenches versus spectral statistics](notebooks/11_quench_vs_spectral_statistics.ipynb) | Eight deliberately nonthermal h=0 eigenstates quenched to all fourteen fields; Rigol-style DE/MC/canonical curves, matched N=12 spectra, operational settling times, quantum versus temporal fluctuations, matrix elements, and sensitivity checks. |
| [12 · Simple ETH walkthrough](notebooks/12_simple_eth.ipynb) | N=14 all-sector comparison of h=0 and h=0.5 in [-0.5,0.5] on central sites 7 and 8; seventeen-field sweep through h=3 in the level-statistics symmetry sectors; N=6,8,10,12,14 size sweep at h=0.5 in R=+1. Reports RMS and maximum microcanonical deviations for transverse polarization and bond correlation, with independent full-basis checks. Earlier N=12 outputs are archived. |
| [13 · Srednicki exploration](notebooks/13_srednicki_exploration.ipynb) | Engineered versus randomized phases at fixed energy probabilities; shell-width sweep; phase distributions, weighted gap counting, size and late-time controls, and independent full-space propagation checks. |
| [14 · Nonthermal phases and their decay](notebooks/14_srednicki_dephasing.ipynb) | Concise, independently executable version: two main figures showing the phase comparison and energy-width scaling; distinguishes early relaxation from a proposed 1/t tail. |
| [15 · Fourteen-spin dynamics sweep](notebooks/15_n14_srednicki_sweep.ipynb) | N=14 at seventeen fields through h=3: optimized central transverse polarization, 32 fixed-probability random-phase controls, three shell widths, late-time views, physical quantum-uncertainty bars, and 3D/heatmap matrix-element plots ranked by initial probability. Includes sweep summaries and independent full-space first/second-moment checks. Reuses the complete cached eigensystems. |
| [16 · Dephasing across local observables](notebooks/16_dephasing_observable_sweep.ipynb) | Six fixed combinations of central X, Z, XX, ZZ, and symmetric XZ at h=0.1,0.2,0.3,0.5 and three shell widths: 72 optimized preparations. Compares physical and energy-rescaled first-crossing times, all initial traces, and log-binned RMS decay. Full-space verification for every preparation and regression checks against all twelve original X traces. |

## How to read the code

Experimental choices and parameter loops are in the notebooks. Shared linear
algebra is in [notebook_helpers.py](notebook_helpers.py). It uses the original
modules: [models.py](models.py), [states.py](states.py),
[ensembles.py](ensembles.py), and [diagnostics.py](diagnostics.py).

The principal numerical operations are:

- `scipy.linalg.eigh`: diagonalize Hermitian Hamiltonians or a local observable
  expressed in the selected energy basis.
- `V_R @ c`: add the selected energy eigenvectors with coefficients `c`.
- `reshape`, `transpose`, and `A @ A.conj().T`: form a subsystem density matrix
  without constructing the full many-body density matrix.
- `np.linalg.eigvalsh`: evaluate trace norm distances from the eigenvalues of the
  difference of two small Hermitian matrices.
- `c * np.exp(-1j * E * t)`: exact spectral evolution in units hbar=1.
  Sampling times is not numerical integration of the Schrodinger equation;
  finite-time averages still depend on the selected time window and grid.
- `scipy.sparse.linalg.eigsh`: used only for the initial ground state in the
  global quench, where a single eigenvector suffices.

The 18 foundational tests include explicit trace-norm and bound conventions
and compare batched spectral evolution against an independent matrix exponential.
Four independent XXZ checks
compare against explicit spin matrices, an analytic two-spin spectrum,
free-fermion many-body energies, and one-particle correlation-matrix dynamics
and entanglement. Run `.venv/bin/python -m unittest discover -s tests -v`.
The notebooks also check physical identities, energy/norm conservation,
symmetry labels, and sampling errors.

## Model and comparison conventions

The default open spin chain is

$$H=-\sum_{i=0}^{N-2}Z_iZ_{i+1}-1.05\sum_iX_i-h\sum_iZ_i.$$

X and Z are Pauli matrices, not spin matrices divided by two. The first term
favors aligned neighboring Z spins; X flips a spin coherently; the longitudinal
field biases its Z orientation. Site 0 is the leftmost binary digit and
Z|0>=+|0>. Total Z magnetization is not conserved. The model is an isolated
spin system with no particle reservoir or dissipative bath.

The main comparison is h=0 (integrable) versus h=0.5. We use two
central spins and a fixed absolute shell half-width 0.5, usually centered at
zero energy. Sizes run from 6 to 12; dynamics use 8,10,12. Alternate choices
are stated in their cells. The common diagnostic is

$$D(\rho_S,\Omega_S)=\|\rho_S-\Omega_S\|_1.$$

This is the paper's unhalved trace norm, with range [0,2]. The scalar helper is
`trace_norm_distance`; notebook helpers retain the short names `distance` and
`distances`. Saved distance statistics and figures use this same convention.

Notebooks 01,02,06 include **all** symmetry sectors. Notebooks 03,04,05 use
reflection parity +1, and also spin-flip parity +1 at h=0. Every dynamics
reference uses the same conserved sector as the initial state. Thus shell
populations and some numerical means differ between notebooks. Notebook 03
recomputes its own Haar/eigenstate references for its unified comparison.
Level-statistics diagnostics use separate conserved symmetry sectors.

Notebook 01a also includes all sectors. Notebook 10 preserves the occupied
symmetry-sector probabilities of its product states in the thermal references.
Notebook 11 uses reflection +1 throughout, with spin-flip +1 also imposed at
h=0. Its eight preparations are the four lowest and four highest central-X
expectations among the 80 initial-sector levels in [-0.5,0.5]. These same
states are used at every final field, and all start at least 0.33 away from
their final central-X thermal predictions. They are deliberately selected,
not random or representative samples of the shell.

The longitudinal field is called **h** throughout the code and notebooks.
Notebook 09 fixes J=1 and g=1.05 and compares fourteen h values from 0 to 1 at N=14.
It uses eigenvalues only, with reflection +1 and also spin-flip +1 at h=0.
Its spacing histograms compare the Poisson and Wigner curves in one figure.

The dephased ensemble retains coherence within exactly degenerate energy
blocks. Haar averages, eigenstate averages, finite time averages, and statistical
ensembles are distinguished. Equilibration around a dephased state does not
imply agreement with the microcanonical state.

Notebook 15 uses reflection +1 throughout, with spin-flip +1 additionally at
h=0, matching the cached N=14 sweep and the level-statistics sectors. It measures
(X_7+X_8)/2 with one-based site labels. Its expectation agrees with either central
X within this reflection sector, but its measurement variance is different:
A^2=(I+X_7 X_8)/2. The second moment is projected separately; squaring the
shell-projected A would discard contributions outside the shell.
Initial states are optimized independently at each field
and shell width; this is not one preparation quenched to seventeen Hamiltonians.
The original fourteen full eigensystem caches completed and passed all-vector residual
checks; the largest recorded residual is 3.35e-13 or smaller. Completion and
individual validation records are in `results/n14_eigensystem_sweep/`.

The additional N=14 fields h=1.5, 2, 3, 5, and 10 use the same J=1, g=1.05,
open chain and reflection +1 sector (8,256 levels per field). Their complete
eigenvalues and eigenvectors use the same cache filenames in `results/spectra/`,
and can be loaded with `spectrum(14, h, reflection=1)` from `notebook_helpers`.
Their separate run manifest is
`results/n14_eigensystem_sweep/progress_high_fields.json`; each `h*.json` records
all-vector norm and residual checks plus sampled orthogonality. An
`energy_error` of null means no earlier eigenvalue-only reference was available.
The original fourteen-field eigensystem manifest retains its existing field selection.
Notebook 15 additionally includes h=1.5, 2, and 3 in all dynamics sweeps.
Its final diagnostics show the signed window-mean offset from microcanonical,
RMS deviation, and temporal standard deviation, with a separate comparison
between two time windows and exact independent-phase ensemble moments. All five additional caches passed validation and read-back
through the normal loader; see `verification_high_fields.json` in the same
manifest directory. Their largest eigen-equation residual is 1.33e-12, and
their total compressed size is 5.23 GB. For later shell analyses, |E| <= 0.5
contains respectively 419, 353, 146, 5, and 0 states at these five fields;
in particular, h=10 needs a different energy window. To run or resume the
additional cache sweep:

```sh
.venv/bin/python -u experiments/cache_n14_sweep.py --fields 1.5 2 3 5 10 --progress-file progress_high_fields.json
```

Notebook 07 keeps the Ising conventions above. Notebook 08 introduces a
separate open random-field XXZ model:

$$H=\sum_i(S_i^xS_{i+1}^x+S_i^yS_{i+1}^y+\Delta S_i^zS_{i+1}^z)+\sum_i h_iS_i^z.$$

Here **S=sigma/2**, fields are uniform in [-W,W], and all calculations use
total Sz=0. Delta=1 is interacting; Delta=0 is the noninteracting Anderson
control. Generic random fields break reflection and spin flip, so those
sectors are not imposed. Disorder realizations, not individual levels,
are the independent units used for standard errors. Normalized disorder
patterns are shared across W and between interaction controls.

## What the saved runs show

Notebook 16's complete 72-preparation calculation and full-space checks took
38.2 seconds using cached N=14 eigensystems. Each observable is normalized by
its physical two-spin operator norm and maximized separately in each shell.
The first 1/e crossing times range from 1.37 to 9.93 in units of hbar/J;
after multiplying by the prepared state's actual energy standard deviation,
they range from 0.872 to 1.688, with median 1.059. Rescaling reduces the
within-group logarithmic spread in all 24 observable/field groups; the median
remaining spread is 20.5% of the original. This supports an approximate
inverse-energy-width initial-relaxation scale, not exact curve collapse,
a settling-time law, or a universal late-time 1/t tail. Three-width fits give
exponents from 0.54 to 1.11, with median 0.83. Independent full-space observable
checks agree within 1.9e-15, and all twelve X traces match notebook 15 within
4.8e-15. The executable implementation is
`experiments/dephasing_observable_sweep.py`; run it with `--plots-only` to
regenerate figures from saved results or `--force` to recompute this experiment.

Notebook 15's initial N=14 dynamics sweep ran in about 104 seconds using the
cached eigensystems. At h=0, the engineered observable starts at 0.704 and its
DE–MC offset is 0.323. At h=0.5 the offset is 0.00174, with late MC RMS error
0.0143 over t=600–800. Effective participation rises from 8.8 to 177.9 between
these examples. Each field now has phase-comparison, three-width,
quantum-fluctuation, and matrix-element figures, plus three sweep overviews.
The matrix displays retain the 200 most occupied eigenstates and label their
captured probability; all calculations use the full preparation shell.
Independent full-space propagation agrees within
8.6e-15 across all fields. The h-dependent preparations, finite-size fluctuations,
and distinction between initial decay and thermal agreement remain explicit.

The quantum-fluctuation extension computes the physical second moment of the
two-spin average, including matrix-element contributions outside the preparation
shell. At h=0.5 over t=600–800, the RMS quantum spread is 0.6939 and the temporal
standard deviation of the mean is 0.01358 (ratio 51.1). Direct full-space first
and second moments agree with the projected calculations within 1.2e-14.
At h=0 only 1.09% of off-diagonal observable entries exceed 1e-10; at h=0.5 all
do, while the largest magnitude drops from 0.256 to 0.0705. The corresponding
RMS magnitudes remain similar (0.0162 and 0.0144). A tall diagonal ridge is not
required for this near-zero-mean polarization. The updated complete run,
including 59 figures and validation, took about 150 seconds using the caches.

Notebook 14 isolates phase coherence by keeping every energy probability fixed.
At h=0.5 the engineered central-X value starts at 0.651, while its diagonal and
microcanonical values are 0.0262 and 0.0108. Its late RMS about DE is 0.0267.
At h=0 the diagonal value is 0.538 despite the near-zero MC value; randomizing
phases cannot remove that offset. For shell half-widths 0.25, 0.5, and 1,
the first 1/e crossings lie at t*DeltaE/hbar=1.02–1.15. The early curves
approximately collapse, but no sustained 1/t tail is resolved above the
finite-size fluctuation floor. These are engineered preparations, not a
universal rate law. Notebook 13 adds four-shell, gap-counting and size controls.

The simple Theorem 1 calculation at h=0.5 has d_R=308, d_S=4 and
d_E_eff=447.6805. With epsilon=d_R^(-1/3), eta=0.2426 and eta'=1.9759:
the probability upper bound is vacuous at this size even though the sampled
mean trace norm is about 0.0633. The energy table counts 318/4096 levels
inside [-0.5,0.5] at h=0 and 308/4096 at h=0.5.

In notebook 11, the default central-X settling times to the microcanonical
prediction are 28, 23.5, 22.25 and 22 (in hbar/J) for h=0.2,0.3,0.5,1.
The weaker fields do not satisfy the criterion through t=400. This uses a
20-unit trailing RMS window over eight preparations, tolerance 0.05, and
requires continued agreement through the remaining observation interval.
The minimum reportable time is therefore 20. Sensitivity tables and separate
t=800..1000 data prevent treating these numbers as universal decay constants.
The h=0 control is stationary and nonthermal. At h=0.05 the spacing statistics
are closer to Wigner than Poisson but the late MC RMS error is still 0.137;
at h=0.5 it is 0.020. Strong quenches broaden the energy distribution, which
also limits comparison to a narrow MC window. Level statistics alone do not
determine the relaxation time or thermal agreement.

At N=12, the all-sector two-spin Haar mean distance is about 0.064 at either
field. The mean eigenstate distance is 0.449 at h=0 and 0.101 at h=0.5.
This separates typicality of random superpositions from properties of the
energy eigenbasis.

For the shell-prepared twelve-spin states, the dephased–microcanonical distance
is 0.686 versus 0.0169. Their participation numbers differ substantially
(2.5 versus 49), so the dynamics cannot be attributed to a single changing
property. The eight-spin integrable extremal state is a stationary eigenstate,
not a relaxation example. These details are kept in the results.

Joining two halves produces an energy width near J. The global reversal quench
has width 6.53J at N=12, h=0.5; only 4.8% of its probability lies in the
comparison window of total width J. This limits its microcanonical comparison.

Typicality bounds do not predict every finite-size trend. At fixed N=10,
widening the zero-energy shell from 44 to 329 states leaves the Haar mean
distance close to 0.120. Nor does a GOE-like gap ratio guarantee uniformly
good eigenstate distances throughout the parameter sweep.

Reducing a full canonical state need not produce the Gibbs state of the
isolated two-spin Hamiltonian. At N=10, beta=0.5, their distance grows from
numerical zero with disconnected boundaries to 0.222 at full coupling.
Finite-system MC comparisons at this temperature contain only 7–12 levels
in the chosen window and are correspondingly sensitive to the window.

Notebook 07 finds that the below-Poisson integrable gap ratios persist in
all four discrete symmetry blocks, while the eigenvalues match independent
free-fermion energies within 1.4e-14. In the nonintegrable chain, off-diagonal
local-observable matrix elements have approximately Gaussian absolute
moments and a variance roughly proportional to inverse local level density.
The integrable matrix elements are instead very sparse; small variance alone
does not establish ETH.

For the disordered interacting chain at N=12, increasing W from 0.5 to 8
changes the mean gap ratio from 0.531 to 0.383 and half-chain eigenstate
entropy from 3.283 to 0.194 nats. The mean two-spin eigenstate distance from
its shell reference grows from 0.131 to 1.275, while the corresponding Haar
mean remains small (0.073 to 0.109). The nearby-energy leave-one-out and
narrower-shell controls preserve the contrast. Strong-disorder quenches
retain local memory beyond the energy-matched thermal prediction; at W=4,
interactions produce additional slow entanglement growth relative to the
paired noninteracting control. The finite-window imbalance is integrated
analytically, avoiding time-grid aliasing in the reported averages.

These are localization signatures at finite size and time. Notebook 08
does not fit a critical disorder or claim that a stable thermodynamic MBL
phase has been demonstrated. Its Neel quenches also have different energy
distributions from the central-spectrum eigenstate study.

These are finite-size observations, not thermodynamic-limit proofs. Each
notebook ends with interpretations for its saved default run. If you change
parameters, revise those written observations after rerunning.

## Saved files and reproducibility

- `results/notebooks/<notebook name>/`: CSV summaries, numerical arrays in
  `.npz`, and parameters/library versions/source hashes in `parameters.json`.
- `figures/notebooks/<notebook name>/`: PNG previews and vector SVG figures.
- `results/spectra/`: cached eigenvalues and eigenvectors in the full bitstring
  basis; these can be regenerated. Use
  `spectrum(..., refresh=True)` after changing Hamiltonian or symmetry code.
- `requirements-lock.txt`: exact installed package versions. Two BLAS threads
  are used per kernel. Last-bit agreement across machines is not guaranteed.

Rerunning overwrites a notebook's default data and figure directories. For a
separate experiment, change `OUT` and `FIG` first. Cached spectra speed reruns.
All simulations run in local Python kernels in this project's `.venv`.
The shared evolution helper uses 32-time batches and separate real and
imaginary products for real eigenvectors. This avoids the macOS native BLAS
segmentation fault observed with full-size real-by-complex multiplication;
small-system comparisons verify the result against a matrix exponential.

For a fresh installation:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --prefix .venv --name statmech --display-name 'Physics 212 (.venv)'
.venv/bin/jupyter lab notebooks
```

The first script experiment remains in
[experiments/canonical_typicality.py](experiments/canonical_typicality.py),
with its original outputs under `results/first_typicality/` and
`figures/first_typicality/`. Its methodology is preserved in
[the first-experiment README](experiments/README_first_typicality.md).
New experiments should follow the notebook workflow above.
