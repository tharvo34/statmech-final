"""First milestone: complex-Haar shell states versus reduced microcanonical.

Run from the project root: .venv/bin/python -m experiments.canonical_typicality
No ETH, time evolution, or isolated-subsystem Gibbs approximation is used here.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time

# Keep Matplotlib's cache inside the project; use a noninteractive plotting backend.
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from models import ising_hamiltonian, diagonalize
from states import haar_coefficients, reduced_density_matrix
from ensembles import energy_shell, reduced_ensemble
from diagnostics import density_matrix_checks, purity, trace_norm_distance, typicality_predictions


def standard_error(values):
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def sample_subspace(vectors, n, sites, count, rng, omega_s):
    """Each column is a coherent pure state V_R c, never a sampled mixture."""
    coefficients = haar_coefficients(vectors.shape[1], count, rng)
    # Batch the dense multiply, then make the small partial traces one at a time.
    states = vectors @ coefficients
    rhos = np.array([reduced_density_matrix(psi, n, sites) for psi in states.T])
    distances = np.array([trace_norm_distance(rho, omega_s) for rho in rhos])
    purities = np.array([purity(rho) for rho in rhos])
    hs_squared = np.array([purity(rho - omega_s) for rho in rhos])
    checkpoints = np.unique(np.geomspace(1, count, 35).astype(int))
    cumulative = np.cumsum(rhos, axis=0)
    mean_rho_distances = np.array([
        trace_norm_distance(cumulative[k - 1] / k, omega_s) for k in checkpoints
    ])
    return {
        "coefficients": coefficients,
        "sample_rhos": rhos,
        "distances": distances,
        "purities": purities,
        "hs_squared": hs_squared,
        "checkpoints": checkpoints,
        "mean_rho_distances": mean_rho_distances,
        "state_norm_max_error": np.max(np.abs(np.sum(np.abs(states)**2, axis=0) - 1)),
    }


def run_case(n, h, args, seed, destination):
    sites = list(range((n - args.subsystem_size) // 2, (n + args.subsystem_size) // 2))
    started = time.perf_counter()
    H = ising_hamiltonian(n, J=args.J, g=args.g, h=h)
    built = time.perf_counter()
    energies, eigenvectors = diagonalize(H)
    diagonalized = time.perf_counter()
    indices = energy_shell(energies, args.center, args.half_width)
    vr = eigenvectors[:, indices]
    omega_s, omega_b = reduced_ensemble(vr, n, sites)
    predictions = typicality_predictions(omega_s, omega_b, len(indices))
    samples = sample_subspace(vr, n, sites, args.samples, np.random.default_rng(seed), omega_s)
    sampled = time.perf_counter()
    rho_checks = [density_matrix_checks(r) for r in samples["sample_rhos"]]
    reference_checks = [density_matrix_checks(r) for r in [omega_s, omega_b]]
    all_checks = rho_checks + reference_checks
    checks = {
        "hamiltonian_hermiticity_max_error": float(abs(H - H.conj().T).max()),
        "eigenvector_orthogonality_max_error": float(np.max(np.abs(eigenvectors.conj().T @ eigenvectors - np.eye(2**n)))),
        "eigenpair_max_absolute_residual": float(np.max(np.abs(H @ eigenvectors - eigenvectors * energies))),
        "state_norm_max_error": float(samples["state_norm_max_error"]),
        "rho_trace_max_error": max(r["trace_error"] for r in all_checks),
        "rho_hermiticity_max_error": max(r["hermiticity_error"] for r in all_checks),
        "rho_min_eigenvalue": min(r["min_eigenvalue"] for r in all_checks),
        "min_sample_distance": float(samples["distances"].min()),
        "max_sample_distance": float(samples["distances"].max()),
    }
    if any(v > 1e-10 for k, v in checks.items() if "error" in k or "residual" in k):
        raise RuntimeError(f"Numerical consistency check failed: {checks}")
    if checks["rho_min_eigenvalue"] < -1e-10 or not (0 <= checks["min_sample_distance"] <= checks["max_sample_distance"] <= 2 + 1e-10):
        raise RuntimeError(f"Density-matrix or distance check failed: {checks}")
    key = f"N{n}_h{h:g}"
    row = {
        "case": key, "N": n, "h": h, "J": args.J, "g": args.g,
        "subsystem_sites": ",".join(map(str, sites)), "d_S": 2**len(sites),
        "d_B": 2**(n - len(sites)), "d_R": len(indices),
        "shell_center": args.center, "shell_half_width": args.half_width,
        "shell_energy_min": float(energies[indices].min()),
        "shell_energy_max": float(energies[indices].max()),
        "microcanonical_energy_mean": float(energies[indices].mean()),
        "microcanonical_energy_std": float(energies[indices].std()),
        "samples": args.samples, "seed": seed,
        "distance_mean": float(samples["distances"].mean()),
        "distance_sem": standard_error(samples["distances"]),
        "distance_std": float(samples["distances"].std(ddof=1)),
        "distance_q10": float(np.quantile(samples["distances"], .1)),
        "distance_median": float(np.median(samples["distances"])),
        "distance_q90": float(np.quantile(samples["distances"], .9)),
        "purity_mean": float(samples["purities"].mean()),
        "purity_sem": standard_error(samples["purities"]),
        "hs_squared_mean": float(samples["hs_squared"].mean()),
        "hs_squared_sem": standard_error(samples["hs_squared"]),
        "distance_sample_mean_rho": float(samples["mean_rho_distances"][-1]),
        "distance_omega_s_to_maximally_mixed": trace_norm_distance(omega_s, np.eye(2**len(sites)) / 2**len(sites)),
        **predictions,
        "build_seconds": built - started, "diagonalization_seconds": diagonalized - built,
        "ensemble_and_sampling_seconds": sampled - diagonalized,
        "dense_h_plus_eigenvectors_MiB": float(2 * eigenvectors.nbytes / 2**20),
    }
    row["purity_z_score"] = (row["purity_mean"] - row["haar_purity_exact"]) / row["purity_sem"] if row["purity_sem"] > 1e-14 else None
    checks["purity_within_6_sem"] = abs(row["purity_mean"] - row["haar_purity_exact"]) <= 6 * row["purity_sem"] + 1e-12
    checks["hs_second_moment_within_6_sem"] = abs(row["hs_squared_mean"] - row["haar_hs_squared_exact"]) <= 6 * row["hs_squared_sem"] + 1e-12
    checks["mean_distance_consistent_with_bound"] = bool(row["distance_mean"] <= row["psw_mean_distance_bound"] + 6 * row["distance_sem"] + 1e-12)
    # These flags are diagnostics with sampling uncertainty, not deterministic proofs.
    np.savez_compressed(destination / f"{key}.npz", energies=energies, eigenvectors=eigenvectors,
                        shell_indices=indices, subsystem_sites=sites, omega_s=omega_s,
                        omega_b=omega_b, **samples)
    print(f"{key}: d_R={len(indices):3d}, mean D={row['distance_mean']:.5f} +/- {row['distance_sem']:.5f} (SE), "
          f"PSW={row['psw_mean_distance_bound']:.5f}, ED={row['diagonalization_seconds']:.4f}s", flush=True)
    return row, checks, samples


def full_space_validation(seed, destination):
    n, sites, count = 6, [2, 3], 4000
    ds, db = 4, 16
    omega_s = np.eye(ds) / ds
    samples = sample_subspace(np.eye(2**n), n, sites, count, np.random.default_rng(seed), omega_s)
    exact = (ds + db) / (ds * db + 1)
    mean, sem = float(samples["purities"].mean()), standard_error(samples["purities"])
    result = {"N": n, "sites": sites, "samples": count, "seed": seed,
              "purity_exact": exact, "purity_mean": mean, "purity_sem": sem,
              "purity_z_score": (mean - exact) / sem,
              "purity_within_6_sem": abs(mean - exact) <= 6 * sem,
              "distance_sample_mean_rho": float(samples["mean_rho_distances"][-1])}
    np.savez_compressed(destination / "full_space_validation.npz", **samples)
    return result


def make_figures(rows, samples_by_case, full_check, destination):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 11, "savefig.dpi": 200, "pdf.fonttype": 42})
    sizes = sorted({r["N"] for r in rows})
    fields = sorted({r["h"] for r in rows})
    colors = dict(zip(sizes, plt.cm.viridis(np.linspace(.2, .75, len(sizes)))))
    first = rows[0]
    lower = first["shell_center"] - first["shell_half_width"]
    upper = first["shell_center"] + first["shell_half_width"]
    context = (rf"$J={first['J']:g},\ g={first['g']:g};\ E\in[{lower:g},{upper:g}]$; "
               rf"central subsystem: $d_S={first['d_S']}$; {first['samples']:,} Haar draws per shell")
    def save(fig, name):
        fig.supxlabel(context, fontsize=9)
        fig.savefig(destination / f"{name}.png", bbox_inches="tight")
        fig.savefig(destination / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, len(fields), figsize=(5.3 * len(fields), 4.5), squeeze=False, sharey=True, layout="constrained")
    max_d = max(max(samples_by_case[r["case"]]["distances"]) for r in rows)
    bins = np.linspace(0, min(1, max_d * 1.05), 26)
    for ax, h in zip(axes[0], fields):
        subset = [r for r in rows if r["h"] == h]
        for r in subset:
            color = colors[r["N"]]
            ax.hist(samples_by_case[r["case"]]["distances"], bins=bins, density=True,
                    alpha=.35, color=color, edgecolor=color,
                    label=rf"$N={r['N']},\ d_R={r['d_R']}$")
            ax.axvline(r["distance_mean"], color=color, lw=2)
            ax.axvline(r["psw_mean_distance_bound"], color=color, lw=1.5, ls="--")
        ax.set(title=rf"$h={h:g}$", xlabel=r"Trace norm distance $D(\rho_S(\psi),\Omega_S)$", ylabel="Probability density over Haar draws")
        ax.legend(frameon=False, loc="upper right")
        ax.set_xlim(left=0)
    fig.suptitle("Complex Haar states in the energy shell\nSolid: sample mean; dashed: PSW upper bound on the population mean", fontsize=12)
    save(fig, "typicality_distributions")

    fig, axes = plt.subplots(1, len(fields), figsize=(5.3 * len(fields), 4.6), squeeze=False, sharey=True, layout="constrained")
    comparison_ymax = 1.1 * max(max(r["psw_mean_distance_bound"], r["distance_q90"],
                                   r["distance_mean"] + r["distance_sem"]) for r in rows)
    for ax, h in zip(axes[0], fields):
        rr = sorted([r for r in rows if r["h"] == h], key=lambda r: r["N"])
        ns = [r["N"] for r in rr]
        ax.fill_between(ns, [r["distance_q10"] for r in rr], [r["distance_q90"] for r in rr],
                        alpha=.18, color="#337e8c", label="10th-90th percentiles of states")
        ax.errorbar(ns, [r["distance_mean"] for r in rr], yerr=[r["distance_sem"] for r in rr],
                    fmt="o-", color="#20687a", capsize=4, label="Haar sample mean +/- 1 SE")
        ax.plot(ns, [r["psw_mean_distance_bound"] for r in rr], "s--", color="#aa5923", label="PSW mean bound")
        ax.plot(ns, [r["second_moment_mean_distance_bound"] for r in rr], "^:", color="#5a466b", label="Exact-second-moment mean bound")
        ax.set(title=rf"$h={h:g}$", xlabel="Total number of spins N", ylabel="Trace norm distance", ylim=(0, comparison_ymax), xticks=ns)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Fixed subsystem and fixed absolute energy window\nTwo sizes provide a first comparison, not a scaling law", fontsize=12)
    save(fig, "typicality_size_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.6), layout="constrained")
    for r in rows:
        s = samples_by_case[r["case"]]
        axes[0].loglog(s["checkpoints"], s["mean_rho_distances"], label=rf"$N={r['N']},h={r['h']:g}$")
    axes[0].set(xlabel="Number M of independent Haar states averaged", ylabel=r"$D(M^{-1}\sum_{j=1}^M\rho_S^{(j)},\Omega_S)$", title="Sample-average density matrix")
    axes[0].legend(frameon=False, fontsize=9)
    labels = [f"N={r['N']}\nh={r['h']:g}" for r in rows] + ["Full space\nN=6, M=4,000"]
    residuals = [r["purity_mean"] - r["haar_purity_exact"] for r in rows] + [full_check["purity_mean"] - full_check["purity_exact"]]
    sems = [r["purity_sem"] for r in rows] + [full_check["purity_sem"]]
    axes[1].axhline(0, color="0.4", lw=1)
    axes[1].errorbar(range(len(labels)), residuals, yerr=np.array(sems) * 2, fmt="o", capsize=5, color="#20687a")
    axes[1].set(xticks=range(len(labels)), xticklabels=labels, ylabel="Sample mean purity - exact Haar mean purity", title="Exact second-moment checks (bars: +/- 2 SE)")
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.suptitle("Sampling validation: these are averages over independent pure states, not time averages", fontsize=12)
    save(fig, "typicality_validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[6, 8])
    parser.add_argument("--h-values", type=float, nargs="+", default=[0.0, 0.5])
    parser.add_argument("--subsystem-size", type=int, default=2)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--g", type=float, default=1.05)
    parser.add_argument("--center", type=float, default=0.0)
    parser.add_argument("--half-width", type=float, default=0.5)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2122026)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "first_typicality")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures" / "first_typicality")
    args = parser.parse_args()
    if args.samples < 2 or not 1 <= args.subsystem_size < min(args.sizes) or max(args.sizes) > 10:
        parser.error("Use >=2 samples, 1 <= subsystem-size < every N, and N <= 10 for this initial driver")
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.h_values)) != len(args.h_values):
        parser.error("Sizes and longitudinal fields must not repeat")
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    # Different parameter runs should use different output directories.
    args.output.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    source_paths = [ROOT / name for name in ["models.py", "states.py", "ensembles.py", "diagnostics.py", "experiments/canonical_typicality.py", "tests/test_foundations.py"]]
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "python": platform.python_version(), "platform": platform.platform(),
                "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                "rng": "NumPy default_rng (PCG64); per-case seeds from SeedSequence.spawn",
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                "basis": "site 0 is leftmost/MSB; Z|0>=+|0>; Pauli operators",
                "symmetry": "All symmetry sectors included; no level statistics computed",
                "sampling": "Independent complex Haar states in the full selected energy shell",
                "distance_convention": "D(rho,sigma) = ||rho-sigma||_1; unhalved trace norm; range [0,2]",
                "shell_convention": "Fixed absolute center and half-width, inclusive endpoints with roundoff tolerance"}
    children = np.random.SeedSequence(args.seed).spawn(len(args.sizes) * len(args.h_values) + 1)
    seeds = [int(c.generate_state(1)[0]) for c in children]
    rows, checks, samples_by_case = [], {}, {}
    for n in args.sizes:
        for h in args.h_values:
            row, check, samples = run_case(n, h, args, seeds[len(rows)], args.output)
            rows.append(row)
            checks[row["case"]] = check
            samples_by_case[row["case"]] = samples
    full_check = full_space_validation(seeds[-1], args.output)
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output / "validation.json").write_text(json.dumps({"shell_checks": checks, "full_space": full_check}, indent=2) + "\n")
    make_figures(rows, samples_by_case, full_check, args.figures)
    print(f"Saved data: {args.output}\nSaved figures: {args.figures}", flush=True)
    flags = [v for check in checks.values() for v in check.values() if isinstance(v, bool)]
    if not all(flags) or not full_check["purity_within_6_sem"]:
        print("NOTE: at least one Monte Carlo diagnostic lies outside its tolerance; inspect validation.json.")


if __name__ == "__main__":
    main()
