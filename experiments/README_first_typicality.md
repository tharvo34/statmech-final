# Physics 212: computational foundations

This is the first computational milestone: complex Haar-random **pure states
in an energy shell**, compared with the exact reduced microcanonical state.
The code currently covers Hamiltonians, full exact diagonalization, partial
traces, shell ensembles, sampling, and validation. ETH and time evolution are
subsequent investigations. This README is a code and experiment guide, not a
draft of the final paper.

## Run the calculation

A local Python 3.13 environment is installed in `.venv/`. From this directory:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m experiments.canonical_typicality
```

For a fresh installation, use Python 3.11 or later:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The exact installed versions for the first calculation are recorded in
`requirements-lock.txt` and in the run metadata. Only NumPy, SciPy, and
Matplotlib are direct dependencies; tests use Python's `unittest`.

## Model and conventions

We start with the open mixed-field Ising chain,

$$H=-J\sum_{i=0}^{N-2}Z_iZ_{i+1}-g\sum_{i=0}^{N-1}X_i-h\sum_{i=0}^{N-1}Z_i.$$

The initial comparison uses $J=1$, $g=1.05$, and $h=0,0.5$.
$X,Z$ are Pauli matrices with eigenvalues $\pm1$, **not** spin matrices
$\sigma/2$. Energies and fields are expressed in units of $J=1$.
For future dynamics we will use $\hbar=1$.

- Basis order: $|b_0b_1\cdots b_{N-1}\rangle$, stored at integer
  $\sum_i b_i2^{N-1-i}$. Site 0 is the leftmost / most significant bit.
- $Z_i$ contributes $1-2b_i$; $X_i$ flips bit $N-1-i$.
- The Hamiltonian has no bond joining sites $N-1$ and 0.
- Default subsystem: two central spins, $S=(2,3)$ for $N=6$ and $S=(3,4)$
  for $N=8$, using zero-based indices. All other spins are the bath.
- Subsystem basis order follows the supplied `sites` list; bath sites are
  ordered increasingly. Noncontiguous and reversed subsystem orders work.

Why start here? The spin Hilbert space factors exactly into spatial subsystem
and bath factors. We can therefore validate the partial trace immediately,
and later vary integrability within the same model. At $h=0$ this is
the integrable transverse-field Ising chain; generic nonzero longitudinal
fields break that integrability. We will still test, rather than assume,
the finite-size ETH behavior at $h=0.5$. Ising chains with transverse
and longitudinal fields are also used in
[Kim, Ikeda, and Huse's numerical ETH study](https://arxiv.org/abs/1408.0535).
Their boundary conditions and parameters differ from ours.

A smaller hard-core boson model would be closer to
[Rigol, Dunjko, and Olshanii](https://arxiv.org/abs/0708.1324), especially for
transport and particle occupations. It requires specifying a geometry and
handling a fixed-particle-number basis whose spatial factors do not form a
simple tensor product. That is a useful later comparison, but unnecessary
for establishing this first framework. We have not reproduced Rigol's lattice.

## Precisely what is sampled and compared

For every $N$ and $h$, diagonalize the complete Hamiltonian:
$HV=V\operatorname{diag}(E_\alpha)$, with orthonormal eigenvectors as columns.
Select **all** eigenvectors whose energies lie in the inclusive interval
$[E_0-\Delta E,E_0+\Delta E]=[-0.5,0.5]$.
Here $\Delta E$ is a half-width. This is a fixed absolute energy window,
not a fixed energy-density width or fixed number of eigenstates. A roundoff
allowance of $10^{-12}$ times the spectral scale is used at the endpoints.
An empty shell raises an error.

Let $V_R$ contain the selected columns and let $d_R$ be their number.
The exact mixed-state reference is

$$\omega_R=V_RV_R^\dagger/d_R,\qquad
\Omega_S=\frac1{d_R}\sum_{\alpha\in R}\operatorname{Tr}_B|E_\alpha\rangle\langle E_\alpha|.$$

We do not construct the full matrix $\omega_R$ in the experiment. Its
reduced states are obtained by summing partial traces of the eigenvectors.
The equal eigenstate weights here define the microcanonical ensemble.

For each independent Haar draw, generate complex Gaussian coefficients
$z_\alpha=x_\alpha+iy_\alpha$, with all $x_\alpha,y_\alpha$ independent
standard normal variables. Normalize $c=z/\|z\|_2$ and construct

$$|\psi\rangle=V_Rc.$$

This induces the uniform complex Haar measure on the unit sphere of the
shell. It retains the coherences between different energies. Normalizing
real Gaussian coefficients would sample a different distribution; choosing
one random eigenvector would also be a different experiment.

To trace out the bath, reshape and permute $\psi$ into $A_{sb}$, then compute
$\rho_S=AA^\dagger$. The physical bath matrix is $A^T A^*$.
There is no full $|\psi\rangle\langle\psi|$ allocation.

Each plotted distance is

$$D(\rho_S,\Omega_S)=\sum_j|\nu_j|,$$

where $\nu_j$ are the eigenvalues of the Hermitian difference
$\rho_S-\Omega_S$. The initial run uses 1,000 independent states per case.
All means, histograms, percentiles, and standard errors refer to **this
distribution of pure states**, never to a time average.

## Exact predictions and their interpretation

Write $p_S=\operatorname{Tr}\Omega_S^2$ and
$p_B=\operatorname{Tr}\Omega_B^2$, and define $d_B^{\rm eff}=1/p_B$.
For the complex Haar measure on the shell, the following are exact:

$$\mathbb E_{\rm Haar}[\rho_S]=\Omega_S,$$
$$\mathbb E_{\rm Haar}[\operatorname{Tr}\rho_S^2]
=\frac{d_R}{d_R+1}(p_S+p_B).$$

The second identity follows from
$\mathbb E[(|c\rangle\langle c|)^{\otimes2}]=(I+F)/[d_R(d_R+1)]$,
with $F$ the swap on the two shell copies. Using
$\|M\|_1\le\sqrt{d_S}\|M\|_2$ and Cauchy-Schwarz gives

$$\mathbb E_{\rm Haar}[D]\le
\sqrt{d_S\frac{d_Rp_B-p_S}{d_R+1}}
\le\sqrt{\frac{d_S}{d_B^{\rm eff}}}.$$

The last expression is the Popescu-Short-Winter mean bound in the paper's unhalved trace-norm
convention used here; $0\leq D\leq2$.
The middle expression keeps the exact second moment instead of weakening it.
See [Popescu, Short, and Winter, Eq. (18) and Section V](https://arxiv.org/html/quant-ph/0511225v3).

These are bounds on the **population mean**, not ceilings for individual
states. The plots leave the bounds unclipped even when they exceed two;
the trivial $D\le2$ can then be tighter. Monte Carlo means have sampling
uncertainty. The standard error is the sample standard deviation divided
by $\sqrt{M}$; it describes uncertainty in the mean, not the spread of states.

For full-Hilbert-space validation, $\Omega_S=I/d_S$, $\Omega_B=I/d_B$ and

$$\mathbb E_{\rm Haar}[\operatorname{Tr}\rho_S^2]
=\frac{d_S+d_B}{d_Sd_B+1}.$$

The driver runs a separate 4,000-state check for $N=6$, $|S|=2$.
An independent deterministic unit test uses the six Pauli eigenstates in a
two-dimensional shell, an exact complex projective 2-design, to check the
constrained purity identity without statistical uncertainty.

## What each figure asks

Files are saved in `figures/first_typicality/` as PNG and vector PDF.

1. **`typicality_distributions`**: How distinguishable is an individual
   Haar-random state's subsystem from $\Omega_S$? Histograms show the full
   observed spread; solid vertical lines are sample means and dashed lines
   are PSW upper bounds on population means. Histogram height is probability
   density, so it can exceed one.
2. **`typicality_size_comparison`**: With the subsystem and absolute shell
   width fixed, does adding two bath spins reduce the distance? Shading is
   the 10th-90th percentile interval of states. Small error bars are one
   standard error of the mean. Lines joining two sizes are guides, not fits.
3. **`typicality_validation`**: Does the sampler reproduce exact Haar
   identities? The left panel checks the sample-average reduced matrix;
   the right checks average purity against its exact value, with bars of
   two standard errors. The left curve need not decrease monotonically.

The distinction between the first and third figures matters:
$D(\mathbb E\rho_S,\Omega_S)=0$ does **not** imply
$\mathbb E D(\rho_S,\Omega_S)=0$. An average of very different matrices can
equal the reference. The distance histograms test the individual states.

## Saved data and reproducibility

`results/first_typicality/` contains:

- `summary.csv`: parameters, shell dimension and occupied energy range,
  shell mean and standard deviation of energy, distances and their standard
  errors/quantiles, purity, effective bath dimension, exact predictions,
  and timings. The memory number is just dense $H+V$, **not peak memory**.
- `N*_h*.npz`: complete energies/eigenvectors, shell indices, subsystem
  sites, $\Omega_S$, $\Omega_B$, all sampled coefficients and reduced states,
  distances, purities, squared Hilbert-Schmidt distances, and running means.
- `full_space_validation.npz`: raw full-space check samples.
- `validation.json`: residuals, matrix checks, and Monte Carlo diagnostic
  flags. Six-standard-error flags are diagnostics, not mathematical proofs.
- `metadata.json`: actual library versions, platform, UTC timestamp,
  root seed, conventions, parameters, and SHA-256 hashes of source files.
  Per-case seeds are also saved in `summary.csv`. Exact floating-point
  reproduction across BLAS implementations is not guaranteed; saved states
  allow direct reanalysis without drawing new samples.

To inspect a saved sample interactively from the project root:

```python
import numpy as np
from states import reduced_density_matrix
from diagnostics import trace_norm_distance

data = np.load('results/first_typicality/N8_h0.5.npz')
vr = data['eigenvectors'][:, data['shell_indices']]
psi = vr @ data['coefficients'][:, 0]
rho = reduced_density_matrix(psi, 8, data['subsystem_sites'])
print(rho)
print(trace_norm_distance(rho, data['omega_s']))
```

Rerunning the same command overwrites that run's files. Use **both** new
data and figure directories for a changed experiment, for example:

```bash
.venv/bin/python -m experiments.canonical_typicality \
  --subsystem-size 1 --half-width 0.75 \
  --output results/one_spin_wider --figures figures/one_spin_wider
```

Start by reading `models.py`, then `states.py`, `ensembles.py`, and
`diagnostics.py`. `experiments/canonical_typicality.py` assembles those pieces
and saves the evidence. `tests/test_foundations.py` contains independent
Kronecker and explicit-index reference calculations.

## Scope and next decisions

- This energy shell is centered at the exact infinite-temperature mean
  energy $\operatorname{Tr}(H)/2^N=0$, not necessarily the midpoint between
  the lowest and highest eigenvalues. A finite-width shell need not have
  exactly zero mean energy, nor $\Omega_S=I/d_S$. Both deviations are saved.
- The same nominal window can contain different numbers and distributions
  of energies for different fields and sizes. We record those differences;
  they prevent attributing every numerical change directly to integrability.
- All reflection and spin-flip sectors are included. That is a valid shell
  for this geometric typicality experiment. It is **not** a prescription for
  level statistics. Later ETH and dynamics work must treat symmetry sectors,
  conserved quantities, and initial-state sector weights consistently.
- Typicality relative to $\Omega_S$ does not show that $\Omega_S$ is the Gibbs
  state of the isolated two-spin Hamiltonian. Boundary couplings are $J=1$,
  not weak. No Gibbs identification or temperature fit is performed here.
- Two small sizes provide a first numerical comparison. They cannot
  establish a thermodynamic scaling law, a concentration theorem, or ETH.
- Full diagonalization requires the complete eigenbasis. A sparse
  ground-state solver cannot replace it. The initial driver caps $N$ at 10;
  benchmark memory and runtime before extending to 12 or changing how the
  bath purity is evaluated. The baseline runs only $N=6,8$.
- Once these calculations are understood, compare eigenstates against
  Haar draws in the same shell. For dynamics, later compare both the reduced
  microcanonical and the correctly dephased initial-state ensemble. There
  are no time-evolution results in this milestone.
