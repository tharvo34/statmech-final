"""N=14 all-sector energy-shell typicality, without storing a full eigenbasis.

Run with .venv/bin/python experiments/typicality_n14.py.
Only missing symmetry-block eigenvectors in [-0.5,0.5] are diagonalized.
"""
from pathlib import Path
import sys,csv,json,time,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from notebook_helpers import symmetry_basis,state_rhos,bath_state,distances,save_table
from models import ising_hamiltonian
OUT=ROOT/'results/paper/canonical_typicality'
CACHE=ROOT/'results/spectra'
OUT.mkdir(parents=True,exist_ok=True)
N=14;SITES=[6,7];COUNT=100000;BATCH=32;C=1/(18*np.pi**3)

def shell_basis(h):
    target=CACHE/f'shell_N14_J1_g1.05_h{h:g}_all_E-0.5_0.5.npz'
    if target.exists():
        with np.load(target) as a:return a['E_shell'],a['V_shell']
    H=ising_hamiltonian(N,J=1,g=1.05,h=h)
    energies=[];vectors=[];blocks=[]
    for r in [-1,1]:
        for f in ([-1,1] if h==0 else [None]):
            started=time.perf_counter()
            full=CACHE/f'v1_N14_J1_g1.05_h{h:g}_R{r}_F{f}.npz'
            if full.exists():
                with np.load(full) as a:
                    E=a['E'];keep=abs(E)<=.5+1e-12
                    E=E[keep];V=a['V'][:,keep].copy()
                method='cached full-sector spectrum'
            else:
                Q=symmetry_basis(N,r,f)
                B=(Q.T@H@Q).toarray(order='F')
                E,W=eigh(B,subset_by_value=[-.5-1e-12,.5+1e-12],driver='evr',overwrite_a=True)
                V=Q@W
                del B,W,Q
                method='interval eigensolver (complete block shell)'
            residual=np.max(np.linalg.norm(H@V-V*E,axis=0))
            orthogonality=np.max(abs(V.T@V-np.eye(len(E))))
            assert residual<1e-10 and orthogonality<1e-10
            blocks.append(dict(h=h,reflection=r,flip=f,d_R=len(E),residual=residual,
                               orthogonality_error=orthogonality,method=method))
            energies.append(E);vectors.append(V)
            print(f'h={h:g}, R={r}, F={f}: {len(E)} shell states; {time.perf_counter()-started:.1f}s',flush=True)
    E=np.concatenate(energies);V=np.column_stack(vectors);order=np.argsort(E)
    E=E[order];V=V[:,order]
    assert np.max(abs(V.T@V-np.eye(len(E))))<1e-10
    np.savez_compressed(target,E_shell=E,V_shell=V,N=N,h=h,half_width=.5,all_sectors=True)
    save_table(blocks,OUT/f'N14_h{h:g}_shell_checks.csv')
    return E,V

def run():
    threadpool_limits(2)
    new=[]
    for h in [0.,.5]:
        E,V=shell_basis(h)
        dr=len(E);ds=4;db=4096
        saved=OUT/f'size_N14_h{h:g}.npz'
        if saved.exists():
            with np.load(saved) as a:
                assert np.array_equal(a['energies'],E) and np.array_equal(a['sites'],SITES)
                omega=a['omega'];omega_B=a['omega_B']
            assert np.allclose(omega,state_rhos(V,N,SITES).mean(axis=0),atol=1e-12)
        else:
            omega=state_rhos(V,N,SITES).mean(axis=0)
            omega_B=bath_state(V,N,SITES)
        purity_B=np.sum(abs(omega_B)**2);deff=1/purity_B
        assert abs(np.trace(omega_B)-1)<1e-10 and dr/ds-1e-9<=deff<=db+1e-9
        seed=2121400+int(10*h)
        rng=np.random.default_rng(seed)
        rho=np.empty((COUNT,ds,ds),dtype=complex);norm_error=0
        started=time.perf_counter()
        for i in range(0,COUNT,BATCH):
            count=min(BATCH,COUNT-i)
            c=rng.normal(size=(dr,count))+1j*rng.normal(size=(dr,count))
            c/=np.linalg.norm(c,axis=0)
            # Avoid the native mixed-type BLAS multiplication that crashed on this Mac.
            phi=(V@c.real)+1j*(V@c.imag)
            norm_error=max(norm_error,np.max(abs(np.sum(abs(phi)**2,axis=0)-1)))
            rho[i:i+count]=state_rhos(phi,N,SITES)
            if (i+count)%25024==0 or i+count==COUNT:
                print(f'h={h:g}: {i+count:,}/{COUNT:,} samples in {time.perf_counter()-started:.1f}s',flush=True)
        D=distances(rho,omega)
        assert norm_error<1e-10 and np.max(abs(np.trace(rho,axis1=1,axis2=2)-1))<1e-10
        b=np.sqrt(ds/deff);eps=dr**(-1/3);eta=eps+b;eta_prime=2*np.exp(-C*dr*eps**2)
        row=dict(N=N,h=h,subsystem_size=2,center=0,width=.5,d_R=dr,d_B=db,d_B_eff=deff,
                 mean_D=D.mean(),se_D=D.std(ddof=1)/np.sqrt(COUNT),q10=np.quantile(D,.1),
                 q90=np.quantile(D,.9),PSW=b,samples=COUNT,seed=seed,environment_purity=purity_B,
                 epsilon=eps,eta=eta,eta_prime=eta_prime,
                 first_nontrivial_threshold=b+np.sqrt(np.log(2)/(C*dr)),
                 threshold_for_95_percent=b+np.sqrt(np.log(40)/(C*dr)),norm_error=norm_error)
        new.append(row)
        # Reconstruct coefficients from the recorded seed and batch order instead
        # of storing ~1.9 GB of complex coefficients per field.
        np.savez_compressed(OUT/f'size_N14_h{h:g}.npz',energies=E,
            sample_rhos=rho,distances=D,omega=omega,omega_B=omega_B,sites=SITES,
            seed=seed,sampling_batch_size=BATCH,samples=COUNT,rng_algorithm='PCG64',
            sampling_order='per batch: real normals (d_R,batch), imaginary normals; normalize columns')
        print(json.dumps(row),flush=True)
        save_table(new,OUT/'N14_summary.csv')
        del V,omega_B,rho
    # Keep old executed N<=12 runs intact; collect only quantities used in paper figures.
    small_summary=OUT/'size_small_summary.csv'
    old_path=small_summary if small_summary.exists() else ROOT/'results/notebooks/01_canonical_typicality/size_summary.csv'
    old=list(csv.DictReader(old_path.open()))
    keys=['N','h','subsystem_size','center','width','d_R','d_B','d_B_eff','mean_D','se_D','q10','q90','PSW']
    merged=[dict(**{k:float(r[k]) for k in keys},samples=int(float(r.get('samples',500)))) for r in old]+[
        dict(**{k:r[k] for k in keys},samples=COUNT) for r in new]
    save_table(merged,OUT/'size_summary.csv')
    scans=[];thresholds=[]
    for r in new:
        dr=r['d_R'];b=r['PSW'];a=np.load(OUT/f'size_N14_h{r["h"]:g}.npz');D=a['distances']
        for x in np.linspace(0,2,2001):
            raw=2*np.exp(-C*dr*(x-b)**2) if x>b else np.nan
            upper=min(1.,raw) if x>b else 1.
            scans.append(dict(N=N,h=r['h'],threshold_D=x,epsilon=x-b if x>b else np.nan,
                empirical_tail=np.mean(D>=x),PSW_raw_tail_bound=raw,PSW_capped_tail_bound=upper))
        for failure in [1.,.5,.1,.05,.01]:
            eps=np.sqrt(np.log(2/failure)/(C*dr))
            thresholds.append(dict(N=N,h=r['h'],failure_probability=failure,epsilon=eps,
                threshold_D=b+eps,within_physical_range=bool(b+eps<=2)))
    save_table(scans,OUT/'N14_tail_bound_scan.csv');save_table(thresholds,OUT/'N14_probability_thresholds.csv')
    (OUT/'parameters.json').write_text(json.dumps(dict(N=14,J=1,g=1.05,fields=[0,.5],sites=SITES,
        center=0,half_width=.5,symmetry='all sectors',samples=COUNT,seeds=[2121400,2121405],
        sampling_batch_size=BATCH,rng_algorithm='PCG64',
        sampling_order='per batch: real normals (d_R,batch), imaginary normals; normalize columns',
        C=C,epsilon_scan='epsilon=x-b for x>b; x from 0 to 2 in steps of 0.001',
        definition='tail probability P(D>=x), not probability density',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
if __name__=='__main__':run()
