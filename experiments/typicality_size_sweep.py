"""Bring N=6,8,10,12 to 100,000 Haar draws per field; reuse N=14 data."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from threadpoolctl import threadpool_limits
from notebook_helpers import spectrum,center_sites,state_rhos,distances,save_table

OUT=ROOT/'results/paper/canonical_typicality'
OLD=ROOT/'results/notebooks/01_canonical_typicality'
COUNT=100000
BATCH=32
KEYS=['N','h','subsystem_size','center','width','d_R','d_B','d_B_eff',
      'mean_D','se_D','q10','q90','PSW','samples']

def run():
    threadpool_limits(2)
    rows=[]
    checks=[]
    for n in [6,8,10,12]:
        for h in [0.,.5]:
            start=time.perf_counter()
            energies,full=spectrum(n,h)
            indices=np.flatnonzero(abs(energies)<=.5)
            V=full[:,indices].copy();del full
            sites=center_sites(n)
            with np.load(OLD/f'size_N{n}_h{h:g}.npz') as a:
                assert np.array_equal(indices,a['shell_indices'])
                omega=a['omega'];omega_B=a['omega_B']
            assert np.allclose(state_rhos(V,n,sites).mean(axis=0),omega,atol=1e-12)
            dr=len(indices);deff=1/np.sum(abs(omega_B)**2)
            seed=3130000+100*n+int(10*h)
            rng=np.random.default_rng(seed)
            rho=np.empty((COUNT,4,4),dtype=complex)
            norm_error=0.
            for i in range(0,COUNT,BATCH):
                k=min(BATCH,COUNT-i)
                c=rng.normal(size=(dr,k))+1j*rng.normal(size=(dr,k))
                c/=np.linalg.norm(c,axis=0)
                phi=V@c.real+1j*(V@c.imag)
                norm_error=max(norm_error,float(np.max(abs(np.sum(abs(phi)**2,axis=0)-1))))
                rho[i:i+k]=state_rhos(phi,n,sites)
            D=distances(rho,omega)
            trace_error=float(np.max(abs(np.trace(rho,axis1=1,axis2=2)-1)))
            hermiticity_error=float(np.max(abs(rho-rho.conj().transpose(0,2,1))))
            minimum_eigenvalue=float(np.linalg.eigvalsh(rho).min())
            assert max(norm_error,trace_error,hermiticity_error)<1e-10
            assert minimum_eigenvalue>-1e-12 and np.all((D>=0)&(D<=2))
            assert dr/4-1e-9<=deff<=2**(n-2)+1e-9
            np.savez_compressed(OUT/f'size_N{n}_h{h:g}.npz',energies=energies[indices],
                shell_indices=indices,sample_rhos=rho,distances=D,omega=omega,omega_B=omega_B,
                sites=sites,seed=seed,sampling_batch_size=BATCH,samples=COUNT,rng_algorithm='PCG64',
                sampling_order='per batch: real normals (d_R,batch), imaginary normals; normalize columns')
            row=dict(N=n,h=h,subsystem_size=2,center=0,width=.5,d_R=dr,d_B=2**(n-2),
                     d_B_eff=deff,mean_D=D.mean(),se_D=D.std(ddof=1)/np.sqrt(COUNT),
                     q10=np.quantile(D,.1),q90=np.quantile(D,.9),PSW=np.sqrt(4/deff),samples=COUNT)
            rows.append(row)
            checks.append(dict(N=n,h=h,seed=seed,samples=COUNT,norm_error=norm_error,
                               trace_error=trace_error,hermiticity_error=hermiticity_error,
                               minimum_eigenvalue=minimum_eigenvalue,seconds=time.perf_counter()-start))
            print(f'N={n}, h={h:g}: {COUNT:,} draws; mean D={D.mean():.7f}; {checks[-1]["seconds"]:.1f}s',flush=True)
            save_table(rows,OUT/'size_small_summary.csv')
    n14=list(csv.DictReader((OUT/'N14_summary.csv').open()))
    assert all(int(r['samples'])==COUNT for r in n14)
    merged=rows+[{k:float(r[k]) for k in KEYS} for r in n14]
    save_table(merged,OUT/'size_summary.csv')
    save_table(checks,OUT/'size_small_checks.csv')
    (OUT/'size_sampling_parameters.json').write_text(json.dumps(dict(
        N=[6,8,10,12,14],J=1,g=1.05,fields=[0,.5],system='two central spins',
        energy_window=[-.5,.5],symmetry='all sectors',samples_per_case=COUNT,
        total_samples=10*COUNT,sampling_batch_size=BATCH,rng_algorithm='PCG64',
        new_case_seeds=[dict(N=r['N'],h=r['h'],seed=r['seed']) for r in checks],
        sampling_order='per batch: real normals (d_R,batch), imaginary normals; normalize columns',
        N14='Existing 100,000-sample runs reused; see parameters.json',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')

if __name__=='__main__':run()
