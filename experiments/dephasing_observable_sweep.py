"""N=14 dephasing robustness: six local observables, four fields, three widths.

Run with .venv/bin/python experiments/dephasing_observable_sweep.py.
Uses the existing full eigensystem caches; never diagonalizes H.
Notebook 16 exposes the computation and independently reloadable plotting cells.
"""
from pathlib import Path
from time import perf_counter
import argparse
import csv
import gc
import hashlib
import json
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.sparse.linalg import expm_multiply
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from models import ising_hamiltonian

NAME = '16_dephasing_observable_sweep'
DATA = ROOT / 'results/notebooks' / NAME
FIGURES = ROOT / 'figures/notebooks' / NAME
FIELDS = [.1, .2, .3, .5]
WIDTHS = [.25, .5, 1.]
N, G = 14, 1.05
BASIS_NAMES = ['Xbar', 'Zbar', 'XX', 'ZZ', 'XZbar']
OBSERVABLES = [
    dict(id='B1', name='Central X', coefficients=[1, 0, 0, 0, 0]),
    dict(id='B2', name='Central Z', coefficients=[0, 1, 0, 0, 0]),
    dict(id='B3', name='Tilted X/Z', coefficients=[1, .7, 0, 0, 0]),
    dict(id='B4', name='XX and ZZ', coefficients=[0, 0, 1, -.65, 0]),
    dict(id='B5', name='Mixed I', coefficients=[.7, -.4, .5, .3, .8]),
    dict(id='B6', name='Mixed II', coefficients=[-.35, .9, -.55, .7, -.4]),
]
SCALED_TIMES = np.unique(np.r_[0., np.geomspace(.01, .2, 80),
                              np.arange(.2, 120.001, .025)])
BIN_EDGES = np.geomspace(.03, 120, 38)
CHECK_TIMES = np.array([0., .7, 1.4])
CONFIG = dict(version=1, N=N, J=1., g=G, fields=FIELDS, widths=WIDTHS,
              reflection=1, observable_basis=BASIS_NAMES, observables=OBSERVABLES,
              observable_normalization='full two-site operator norm = 1',
              scaled_times=SCALED_TIMES.tolist(), bin_edges=BIN_EDGES.tolist())
CONFIG_HASH = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()


def dump_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_table(path, rows):
    temporary = Path(path).with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_summary():
    with (DATA / 'summary.csv').open() as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in row:
            if key not in ['observable', 'name']:
                row[key] = float(row[key])
    expected = {(h, b['id'], w) for h in FIELDS for b in OBSERVABLES for w in WIDTHS}
    assert {(r['h'], r['observable'], r['width']) for r in rows} == expected
    assert len(rows) == len(expected)
    return rows


def case_path(h, observable, width):
    return DATA / f'{observable}_h{h:g}_w{width:g}.npz'


def local_basis():
    identity = np.eye(2)
    x = np.array([[0., 1.], [1., 0.]])
    z = np.diag([1., -1.])
    return np.array([.5*(np.kron(x, identity)+np.kron(identity, x)),
                     .5*(np.kron(z, identity)+np.kron(identity, z)),
                     np.kron(x, x), np.kron(z, z),
                     .5*(np.kron(x, z)+np.kron(z, x))])


def normalized_observables():
    basis = local_basis()
    swap = np.eye(4)[[0, 2, 1, 3]]
    result = []
    for definition in OBSERVABLES:
        raw = np.array(definition['coefficients'], dtype=float)
        operator = np.einsum('b,bij->ij', raw, basis)
        norm = float(np.max(np.abs(np.linalg.eigvalsh(operator))))
        operator /= norm
        assert np.max(np.abs(swap @ operator @ swap - operator)) < 1e-14
        assert np.max(np.abs(operator-operator.T)) < 1e-14
        assert abs(np.linalg.norm(operator, 2)-1) < 1e-12
        result.append({**definition, 'normalization': norm,
                       'normalized_coefficients': (raw/norm).tolist(),
                       'local_matrix': operator.tolist()})
    return result


def apply_local(matrix, vectors):
    """Independent physical two-site application, with no energy projection."""
    shape = vectors.shape
    tensor = np.asarray(vectors).reshape(64, 4, 64, -1)
    return np.einsum('ij,ajbk->aibk', matrix, tensor, optimize=True).reshape(shape)


def project_basis(v):
    indices = np.arange(2**N)
    flip7 = indices ^ (1 << 7)
    flip8 = indices ^ (1 << 6)
    z7 = 1 - 2*((indices >> 7) & 1)
    z8 = 1 - 2*((indices >> 6) & 1)
    matrices = []
    for j in range(5):
        if j == 0:
            applied = .5*(v[flip7]+v[flip8])
        elif j == 1:
            applied = (.5*(z7+z8))[:, None]*v
        elif j == 2:
            applied = v[indices ^ (1 << 7) ^ (1 << 6)]
        elif j == 3:
            applied = (z7*z8)[:, None]*v
        else:
            applied = .5*(z8[:, None]*v[flip7]+z7[:, None]*v[flip8])
        projected = v.T @ applied
        assert np.max(np.abs(projected-projected.T)) < 1e-11
        matrices.append((projected+projected.T)/2)
    return np.array(matrices)


def expectation(e, matrix, coefficients, times):
    times = np.atleast_1d(times)
    result = np.empty(len(times))
    for start in range(0, len(times), 256):
        stop = min(start+256, len(times))
        z = coefficients[:, None]*np.exp(-1j*e[:, None]*times[None, start:stop])
        # Avoid the native real-matrix/complex-vector BLAS path on macOS.
        mz = matrix @ z.real + 1j*(matrix @ z.imag)
        values = np.sum(z.conj()*mz, axis=0)
        assert np.max(np.abs(values.imag)) < 1e-10
        result[start:stop] = values.real
    return result


def prepare_and_evolve(h, definition, width, energies, matrix):
    keep = np.flatnonzero(np.abs(energies) <= width)
    e = energies[keep]
    m = np.ascontiguousarray(matrix[np.ix_(keep, keep)])
    assert len(e) > 1 and np.min(np.diff(e)) > 1e-10
    values, vectors = eigh(m, subset_by_index=[len(e)-1, len(e)-1], check_finite=False)
    c = vectors[:, 0]
    p = c*c
    a0 = float(values[0])
    mean = float(p@e)
    delta = float(np.sqrt(p@(e-mean)**2))
    de = float(p@np.diag(m))
    mc = float(np.mean(np.diag(m)))
    excess0 = a0-de
    assert excess0 > 1e-8, 'No appreciable initial DE excess; normalization is unsuitable.'
    residual = float(np.linalg.norm(m@c-a0*c))
    assert residual < 1e-10
    assert abs(p.sum()-1) < 1e-12
    off = m.copy()
    np.fill_diagonal(off, 0)
    phase_sigma = float(np.sqrt(np.sum(p[:, None]*p[None, :]*off**2)))
    times = SCALED_TIMES/delta
    trace = expectation(e, m, c, times)
    excess = (trace-de)/excess0
    assert abs(excess[0]-1) < 1e-10
    assert np.max(np.abs(trace)) <= 1+1e-10
    centers, bin_rms = [], []
    for left, right in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        mask = (SCALED_TIMES >= left) & (SCALED_TIMES < right)
        if mask.sum() >= 3:
            centers.append(np.sqrt(left*right))
            bin_rms.append(np.sqrt(np.mean(excess[mask]**2)))

    def crossing(level):
        below = np.flatnonzero(excess <= level)
        if not len(below):
            return np.nan
        index = below[0]
        assert index > 0
        def objective(x):
            return (expectation(e, m, c, [x/delta])[0]-de)/excess0-level
        return float(brentq(objective, SCALED_TIMES[index-1], SCALED_TIMES[index], xtol=1e-11))

    tau_e_scaled, tau_half_scaled = crossing(np.exp(-1)), crossing(.5)
    gaps = e[:, None]-e[None, :]
    curvature = float(c @ ((gaps*gaps*m)@c))
    alpha = curvature/(2*delta**2*excess0)
    assert alpha >= -1e-10
    xcheck = .005
    short_value = (expectation(e, m, c, [xcheck/delta])[0]-de)/excess0
    quadratic_error = float(abs(short_value-(1-alpha*xcheck*xcheck)))
    assert quadratic_error < 2e-7
    check_trace = expectation(e, m, c, CHECK_TIMES)
    row = dict(h=h, observable=definition['id'], name=definition['name'], width=width,
               levels=len(e), mean_energy=mean, delta=delta, a0=a0, de=de, mc=mc,
               initial_excess=excess0, de_minus_mc=de-mc,
               participation=float(1/np.sum(p*p)), phase_sigma=phase_sigma,
               normalized_phase_sigma=phase_sigma/excess0,
               first_e_time=tau_e_scaled/delta, first_e_scaled=tau_e_scaled,
               first_half_time=tau_half_scaled/delta, first_half_scaled=tau_half_scaled,
               short_time_alpha=alpha, eigenvector_residual=residual,
               short_time_quadratic_error=quadratic_error)
    np.savez_compressed(case_path(h, definition['id'], width), E=e, c=c,
                        normalized_coefficients=definition['normalized_coefficients'],
                        times=times, scaled_times=SCALED_TIMES, trace=trace,
                        normalized_excess=excess, bin_x=np.array(centers),
                        bin_rms=np.array(bin_rms), check_times=CHECK_TIMES,
                        check_trace=check_trace)
    check = dict(definition=definition, row=row, state_coefficients=c,
                 keep=keep, check_trace=check_trace)
    return row, check


def verify_field(h, vectors, checks):
    """All 18 preparations checked against the full sparse Hamiltonian."""
    states = np.column_stack([vectors[:, q['keep']] @ q['state_coefficients'] for q in checks])
    hamiltonian = ising_hamiltonian(N, g=G, h=h)
    propagated = expm_multiply(-1j*hamiltonian, states, start=0, stop=1.4, num=3)
    rows = []
    for column, q in enumerate(checks):
        definition, row = q['definition'], q['row']
        state = propagated[:, :, column].T
        applied = apply_local(np.array(definition['local_matrix']), state)
        direct = np.sum(state.conj()*applied, axis=0).real
        mean_energy = np.sum(state.conj()*(hamiltonian@state), axis=0).real
        check = dict(h=h, observable=definition['id'], width=row['width'],
                     full_space_expectation_error=float(np.max(np.abs(direct-q['check_trace']))),
                     full_space_norm_error=float(np.max(np.abs(np.sum(np.abs(state)**2, axis=0)-1))),
                     full_space_energy_error=float(np.max(np.abs(mean_energy-row['mean_energy']))))
        assert max(check[k] for k in check if k.endswith('_error')) < 1e-9, check
        if definition['id'] == 'B1':
            old = ROOT / 'results/notebooks/15_n14_srednicki_sweep' / f"width_h{h:g}_w{row['width']:g}.npz"
            with np.load(old) as previous, np.load(case_path(h, 'B1', row['width'])) as current:
                assert np.array_equal(previous['scaled_times'], current['scaled_times'])
                error = float(np.max(np.abs(previous['normalized_excess']-current['normalized_excess'])))
            assert error < 1e-8
            check['previous_X_trace_error'] = error
        rows.append(check)
    return rows


def make_analysis(rows):
    groups = []
    for h in FIELDS:
        for definition in OBSERVABLES:
            group = sorted([r for r in rows if r['h'] == h and r['observable'] == definition['id']],
                           key=lambda r: r['width'])
            delta = np.array([r['delta'] for r in group])
            raw = np.array([r['first_e_time'] for r in group])
            scaled = np.array([r['first_e_scaled'] for r in group])
            assert np.all(np.isfinite(raw)) and np.all(raw > 0)
            slope, intercept = np.polyfit(np.log(delta), np.log(raw), 1)
            raw_spread, scaled_spread = np.std(np.log(raw)), np.std(np.log(scaled))
            groups.append(dict(h=h, observable=definition['id'], name=definition['name'],
                               width_fit_exponent=float(-slope),
                               raw_log_spread=float(raw_spread), scaled_log_spread=float(scaled_spread),
                               scaled_to_raw_log_spread=float(scaled_spread/raw_spread),
                               scaled_crossing_min=float(scaled.min()),
                               scaled_crossing_max=float(scaled.max())))
    save_table(DATA / 'width_scaling_summary.csv', groups)
    crossings = np.array([r['first_e_scaled'] for r in rows])
    raw_crossings = np.array([r['first_e_time'] for r in rows])
    exponents = np.array([r['width_fit_exponent'] for r in groups])
    report = dict(preparations=len(rows), observable_field_groups=len(groups),
                  scaled_crossing_min=float(crossings.min()),
                  scaled_crossing_median=float(np.median(crossings)),
                  scaled_crossing_max=float(crossings.max()),
                  raw_crossing_min=float(raw_crossings.min()),
                  raw_crossing_median=float(np.median(raw_crossings)),
                  raw_crossing_max=float(raw_crossings.max()),
                  width_exponent_min=float(exponents.min()),
                  width_exponent_median=float(np.median(exponents)),
                  width_exponent_max=float(exponents.max()),
                  groups_with_reduced_log_spread=sum(r['scaled_log_spread'] < r['raw_log_spread'] for r in groups),
                  median_scaled_to_raw_log_spread=float(np.median([r['scaled_to_raw_log_spread'] for r in groups])),
                  min_initial_excess=float(min(r['initial_excess'] for r in rows)),
                  note='Descriptive comparisons, not independent random samples. Exponents use only three widths. First crossing is not settling or equilibration time.')
    dump_json(DATA / 'analysis.json', report)
    return report


def run_sweep(force=False):
    DATA.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    progress = DATA / 'progress.json'
    if not force and progress.exists():
        saved = json.loads(progress.read_text())
        if saved.get('status') == 'complete' and saved.get('config_hash') == CONFIG_HASH:
            rows = read_summary()
            assert all(case_path(r['h'], r['observable'], r['width']).exists() for r in rows)
            print('Loaded all 72 saved preparations; no recomputation needed.', flush=True)
            return rows
    started = perf_counter()
    definitions = normalized_observables()
    dump_json(DATA / 'parameters.json', {**CONFIG, 'config_hash': CONFIG_HASH,
                                       'normalized_observables': definitions})
    all_rows, verification, completed = [], [], []
    with threadpool_limits(2):
        for h in FIELDS:
            field_start = perf_counter()
            dump_json(progress, dict(status='running', current_h=h, completed_fields=completed,
                                     config_hash=CONFIG_HASH))
            print(f'h={h:g}: loading cached eigensystem', flush=True)
            source = ROOT / 'results/spectra' / f'v1_N14_J1_g{G:g}_h{h:g}_R1_FNone.npz'
            with np.load(source) as cache:
                energies = cache['E']
                full_vectors = cache['V']
            selected = np.abs(energies) <= max(WIDTHS)
            e = energies[selected].copy()
            v = np.ascontiguousarray(full_vectors[:, selected])
            del full_vectors, energies
            gc.collect()
            basis = project_basis(v)
            checks = []
            for definition in definitions:
                matrix = np.einsum('b,bij->ij', definition['normalized_coefficients'], basis)
                for width in WIDTHS:
                    row, check = prepare_and_evolve(h, definition, width, e, matrix)
                    all_rows.append(row)
                    checks.append(check)
                print(f"  {definition['id']} {definition['name']}: all three widths done", flush=True)
            verification.extend(verify_field(h, v, checks))
            completed.append(h)
            save_table(DATA / 'summary.csv', all_rows)
            dump_json(DATA / 'verification.json', verification)
            print(f'h={h:g}: full-space checks passed; {perf_counter()-field_start:.1f} s', flush=True)
            del v, basis, checks, matrix
            gc.collect()
    assert len(all_rows) == 72 and len(verification) == 72
    analysis = make_analysis(all_rows)
    elapsed = perf_counter()-started
    dump_json(progress, dict(status='complete', completed_fields=completed, preparations=len(all_rows),
                             config_hash=CONFIG_HASH, elapsed_seconds=elapsed))
    print(f'Completed 72 preparations and independent checks in {elapsed:.1f} s.', flush=True)
    print(json.dumps(analysis, indent=2), flush=True)
    return all_rows


# Plotting functions reload saved arrays; they never rerun the experiment.
def configure_plots():
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 150, 'savefig.dpi': 300})
    FIGURES.mkdir(parents=True, exist_ok=True)
    return plt


WIDTH_COLORS = ['#276aa0', '#c65437', '#388565']
FIELD_COLORS = ['#326b9e', '#de8636', '#258879', '#9758a1']
MARKERS = ['o', 's', '^', 'D', 'v', 'P']


def export_figure(fig, stem):
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(FIGURES / f'{stem}.{extension}', dpi=300)
    return fig


def plot_field(h):
    plt = configure_plots()
    lookup = {(r['h'], r['observable'], r['width']): r for r in read_summary()}
    fig, axes = plt.subplots(6, 2, figsize=(12.5, 17), layout='constrained')
    for row_index, definition in enumerate(OBSERVABLES):
        left, right = axes[row_index]
        for width, color in zip(WIDTHS, WIDTH_COLORS):
            row = lookup[(h, definition['id'], width)]
            with np.load(case_path(h, definition['id'], width)) as q:
                label = rf"$w={width:g}$, $\Delta E={row['delta']:.3f}$"
                left.plot(q['scaled_times'], q['normalized_excess'], color=color, lw=1.3, label=label)
                right.loglog(q['bin_x'], q['bin_rms'], color=color, lw=1.3)
            right.axhline(row['normalized_phase_sigma'], color=color, ls=':', lw=1, alpha=.85)
        left.axhline(0, color='.5', lw=.7)
        left.set(xlim=(0, 12), ylim=(-.22, 1.04),
                 ylabel=r'$[B(t)-B_{\rm DE}]/[B(0)-B_{\rm DE}]$',
                 xlabel=r'$t\Delta E/\hbar$', title=f"{definition['id']} · {definition['name']} · initial relaxation")
        left.legend(frameon=False, fontsize=8, loc='upper right')
        guide = np.geomspace(1, 40, 80)
        right.loglog(guide, .5/guide, '--', color='.35', lw=1)
        right.set(xlim=(.03, 120), ylim=(1e-4, 1.2),
                  xlabel=r'$t\Delta E/\hbar$', ylabel='RMS normalized excess in time bins',
                  title=f"{definition['id']} · decay and fluctuation scales")
    fig.suptitle(f'Six local observables · h = {h:g} · N = 14, J = 1, g = 1.05\n'
                 'Each state maximizes its own observable in its energy shell', fontsize=15)
    fig.supxlabel('Dotted: exact independent-phase standard deviation. Dashed: 0.5/x slope guide, not a fit.', fontsize=10)
    return export_figure(fig, f'dephasing_h{h:g}')


def plot_overview(rescaled=True):
    plt = configure_plots()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(4, 6, figsize=(18, 10), sharex=True, sharey=True, layout='constrained')
    for i, h in enumerate(FIELDS):
        for j, definition in enumerate(OBSERVABLES):
            ax = axes[i, j]
            for width, color in zip(WIDTHS, WIDTH_COLORS):
                with np.load(case_path(h, definition['id'], width)) as q:
                    horizontal = q['scaled_times'] if rescaled else q['times']
                    ax.plot(horizontal, q['normalized_excess'], color=color, lw=1.2)
            ax.axhline(0, color='.65', lw=.7)
            ax.set(xlim=(0, 8) if rescaled else (0, 30), ylim=(-.22, 1.04),
                   xticks=[0, 2, 4, 6, 8] if rescaled else [0, 10, 20, 30])
            if i == 0:
                ax.set_title(f"{definition['id']} · {definition['name']}", fontsize=11)
            if j == 0:
                ax.set_ylabel(f'h = {h:g}\nNormalized excess', fontsize=11)
            if i == 3:
                ax.set_xlabel(r'$t\Delta E/\hbar$' if rescaled else r'$t\;(\hbar/J)$')
            ax.tick_params(labelsize=9)
    handles = [Line2D([], [], color=c, label=f'Shell half-width w = {w:g}') for w, c in zip(WIDTHS, WIDTH_COLORS)]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False, fontsize=11)
    axis_label = 'energy-rescaled time' if rescaled else 'physical time'
    fig.suptitle(f'Initial dephasing across 72 preparations · {axis_label}\n'
                 r'$N=14$, $g=1.05$, $R=+1$ · Excess measured relative to each state’s diagonal ensemble', fontsize=16)
    stem = 'dephasing_overview' if rescaled else 'dephasing_overview_physical_time'
    return export_figure(fig, stem)


def plot_timescales():
    plt = configure_plots()
    from matplotlib.lines import Line2D
    rows = read_summary()
    median = float(np.median([r['first_e_scaled'] for r in rows]))
    fig, ax = plt.subplots(figsize=(8.4, 7.2), layout='constrained')
    for h, color in zip(FIELDS, FIELD_COLORS):
        for definition, marker in zip(OBSERVABLES, MARKERS):
            subset = sorted([r for r in rows if r['h'] == h and r['observable'] == definition['id']],
                            key=lambda r: r['delta'])
            delta = [r['delta'] for r in subset]
            ax.loglog(delta, [r['first_e_time'] for r in subset], marker=marker,
                      color=color, lw=.9, ms=5, alpha=.8)
    delta_range = np.geomspace(min(r['delta'] for r in rows)*.9, max(r['delta'] for r in rows)*1.1, 100)
    ax.loglog(delta_range, median/delta_range, 'k--', lw=1.3)
    ax.text(.98, .96, rf'Dashed: $\tau_{{1/e}}={median:.2f}/\Delta E$',
            transform=ax.transAxes, ha='right', va='top', fontsize=12)
    ax.set(xlabel=r'Actual prepared-state energy width $\Delta E$',
           ylabel=r'First $1/e$ crossing time $\tau_{1/e}$')
    ax.grid(alpha=.15)
    handles = [Line2D([], [], color=c, lw=2, label=f'h = {h:g}') for h, c in zip(FIELDS, FIELD_COLORS)]
    handles += [Line2D([], [], color='.35', marker=m, ls='', label=f"{b['id']}: {b['name']}")
                for b, m in zip(OBSERVABLES, MARKERS)]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False, fontsize=9)
    fig.suptitle('Dephasing timescale versus energy width\n'
                 '6 observables × 4 fields × 3 shell widths', fontsize=14)
    return export_figure(fig, 'dephasing_timescales')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true', help='Recompute this experiment, preserving other notebooks.')
    parser.add_argument('--plots-only', action='store_true')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not args.plots_only:
        run_sweep(force=args.force)
    for h in FIELDS:
        plt.close(plot_field(h))
    plt.close(plot_overview())
    plt.close(plot_overview(rescaled=False))
    plt.close(plot_timescales())
    print(f'Figures saved to {FIGURES}', flush=True)


if __name__ == '__main__':
    main()
