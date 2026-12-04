# Statistical mechanics final project

Numerical experiments on canonical typicality, eigenstate thermalization (ETH),
spectral statistics, and dephasing in isolated quantum spin chains. The project
uses exact diagonalization, reduced density matrices, and spectral time evolution.

This is exploratory course-project code. The repository contains the Python
source and all 18 notebooks, with embedded outputs cleared for readable diffs.
Selected figures and small result tables from the original runs are included.
The detailed notebook index, conventions, and interpretation of those runs are in
[PROJECT_NOTES.md](PROJECT_NOTES.md).

## Setup

From the repository root, on macOS or Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name statmech-final --display-name "Python 3 (statmech-final)"
python -m unittest discover -s tests -v
jupyter lab notebooks
```

Select the **Python 3 (statmech-final)** kernel. The existing tests were run using
Python 3.13.3. `requirements.txt` is the normal installation entry point;
`requirements-lock.txt` records the original development environment, including
macOS-specific packages. The N=14 cache-building script uses POSIX `fcntl`.

## Where to start

| Topic | Notebook |
|---|---|
| Canonical typicality and small-system examples | [01](notebooks/01_canonical_typicality.ipynb) |
| A focused twelve-spin Theorem 1 calculation | [01a](notebooks/01a_theorem1_twelve_spins.ipynb) |
| Local ETH comparisons | [12](notebooks/12_simple_eth.ipynb) |
| Engineered phases, random phases, and relaxation | [14](notebooks/14_srednicki_dephasing.ipynb) |
| Larger dynamics sweep across fields | [15](notebooks/15_n14_srednicki_sweep.ipynb) |
| Dephasing across six local observables | [16](notebooks/16_dephasing_observable_sweep.ipynb) |

Notebook 01 is the best first execution target. N=14 studies require substantial
memory and computation; this export does not include the roughly 20 GB of local
eigensystem caches. Running every notebook is not a quick smoke test.

## Reproducing calculations

Most early notebooks compute missing spectra through `notebook_helpers.spectrum`.
Run notebooks from top to bottom, with the working directory set to the repository
root or `notebooks/`. Calculations write new files to the ignored `results/` and
`figures/` directories.

Some later notebooks depend on earlier calculations:

- **01b:** first run notebook 01, then run
  `python experiments/typicality_n14.py` and
  `python experiments/typicality_size_sweep.py`. These create the binary sampling
  data needed by the plotting cells; the archived CSV tables alone do not suffice.
- **11:** run notebook 09 first to generate the N=14 spacing data used in its
  spectral comparisons.
- **15:** run notebook 09, then build the full eigensystems and their manifests:

  ```sh
  python -u experiments/cache_n14_sweep.py
  python -u experiments/cache_n14_sweep.py --fields 1.5 2 3 --progress-file progress_high_fields.json
  ```

  Then run notebook 15 to create its dynamics arrays and figures.
- **16:** run notebook 15 first. Its saved trajectories are used for regression
  comparisons. Then run notebook 16, or
  `python experiments/dephasing_observable_sweep.py`.

Plot-only cells and `--plots-only` require the generated binary arrays. Original
run summaries are archived under `saved_results/`, retaining the layout that was
under `results/`. They are for inspection, not a replacement for those arrays.
Recorded hashes and timings describe the original local runs; absolute local
output paths have been converted to repository-relative paths.

## Repository contents

| Path | Contents |
|---|---|
| `models.py`, `states.py`, `ensembles.py`, `diagnostics.py` | Hamiltonians, quantum states, ensembles, and diagnostics |
| `notebook_helpers.py`, `n14_plot_support.py` | Shared numerical and plotting helpers |
| `notebooks/` | All 18 notebooks; code and explanatory text preserved |
| `experiments/` | Standalone calculations, cache generation, and figure scripts |
| `tests/` | Independent small-system numerical checks |
| `saved_results/` | CSV summaries, JSON parameters/validation records, and text exports |
| `figures/` | Seven selected PNG previews from the original runs |
| `PROJECT_NOTES.md` | Original extended project documentation, with export context |

Downloaded reference papers, proposal PDFs, scratch scripts, virtual environments,
large NumPy arrays, and duplicate figure exports are omitted. The numerical source
code is unchanged from the working project; notebook outputs and kernel metadata
were cleaned for sharing.

## Selected results

Canonical typicality: observed distributions and the mean-distance bound.

![Canonical typicality](figures/paper/canonical_typicality/01_individual_state_distributions.png)

Dephasing: engineered initial phases compared with randomized phases.

![Phase comparison](figures/notebooks/14_srednicki_dephasing/phase_comparison.png)

See [the saved result tables](saved_results/) and [project notes](PROJECT_NOTES.md)
for parameters, conventions, and limitations of these finite-size experiments.
