"""Run serial MoS2/WS2 benchmarks. Pass lcao or a PW cutoff in eV."""
import sys
from pathlib import Path

import numpy as np
from ase.units import Ha
from mos2ws2 import bilayer

from gpaw import GPAW

cases = [[], [(-0.5, 0.5, 3)], [(0.5, 0.5, 3), (-0.5, -0.5, 3)]]


def project(wfs, lcao):
    """Löwdin amplitudes, shape (local orbitals, bands)."""
    if lcao:
        e, u = np.linalg.eigh(wfs.S_MM.data)
        z = (u * np.sqrt(e)) @ u.T.conj()
        return z @ wfs.C_nM.data.T
    from gpaw.new.pw.scissors import dual_orbitals
    b = dual_orbitals(wfs)
    return b.integrate(wfs.psit_nX).conj()


def run(mode, case, mesh=6, npoints=50):
    lcao = mode == 'lcao'
    tag = f'{mode}-{case}'
    if mesh != 6 or npoints != 50:
        tag += f'-{mesh}-{npoints}'
    atoms = bilayer()
    solver = dict(name='scissors', shifts=cases[case])
    options = dict(mode='lcao' if lcao else dict(name='pw', ecut=float(mode)),
                   basis='dzp', nbands='nao' if lcao else 38,
                   kpts=dict(size=(mesh, mesh, 1), gamma=True),
                   eigensolver=solver if case or lcao else None,
                   txt=tag + '.txt')
    atoms.calc = calc = GPAW(**options)
    atoms.get_potential_energy()
    calc.write(tag + '.gpw')
    nocc = int(calc.get_number_of_electrons() / 2)
    vac = calc.dft.potential.get_vacuum_level()
    assert np.isfinite(vac)
    scf_steps = calc.dft.scf_loop.niter
    print(tag, 'SCF steps', scf_steps, 'vacuum', vac, 'occupied', nocc,
          flush=True)
    bp = atoms.cell.bandpath('GMKG', npoints=npoints)
    path = calc.fixed_density(kpts=bp, symmetry='off', txt=tag + '-path.txt',
                              convergence={'bands': nocc + 4,
                                           'eigenvalues': 1e-5})
    x, ticks, labels = bp.get_linear_kpoint_axis()
    wfs_k = list(path.dft.ibzwfs)
    assert len(wfs_k) == npoints
    layers = np.repeat([1, 1, 1, 2, 2, 2], [s.nao for s in wfs_k[0].setups])
    eig = np.array([w.eig_n for w in wfs_k]) * Ha - vac
    occ = np.array([w.occ_n for w in wfs_k])
    a = np.array([project(w, lcao)[:, :nocc + 4] for w in wfs_k])
    weights = np.array([(abs(a[:, layers == t])**2).sum(axis=1)
                        for t in (1, 2)])
    np.savez_compressed(tag + '.npz', eig=eig, occ=occ, tags=layers,
                        a=a, weights=weights, x=x, ticks=ticks, labels=labels,
                        kpts=bp.kpts, nocc=nocc, vacuum=vac, steps=scf_steps,
                        path_steps=path.dft.scf_loop.niter)
    print(tag, 'path gap', eig[:, nocc].min() - eig[:, nocc - 1].max(),
          flush=True)


if __name__ == '__main__':
    for i in range(3):
        if not Path(f'{sys.argv[1]}-{i}.npz').exists():
            run(sys.argv[1], i)
