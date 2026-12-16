"""PAW projection, complex k points and regional PW scissors."""
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.units import Ha

from gpaw import GPAW
from gpaw.core.matrix import Matrix
from gpaw.lcao.scissors import MyMatCalc
from gpaw.new.pw.scissors import ScissorsPWHamiltonian


@pytest.mark.serial
def test_scissors_symmetry():
    atoms = Atoms('H2', positions=[[2, 2, 1.63], [2, 2, 2.37]],
                  cell=[4, 4, 4], pbc=True)
    atoms.calc = GPAW(mode={'name': 'pw', 'ecut': 180}, basis='dzp',
                      eigensolver=dict(name='scissors',
                                       shifts=[(-0.5, 0.5, 1)]), txt=None)
    with pytest.raises(ValueError, match='different scissors shifts'):
        atoms.get_potential_energy()


@pytest.mark.serial
def test_scissors_pw(in_tmp_dir):
    atoms = Atoms('H4', positions=[[x, 2.5, z] for x in (3, 9)
                                   for z in (2.13, 2.87)],
                  cell=(12, 5, 5), pbc=True)
    shifts = [(-1.0, 1.0, 2)]
    atoms.calc = calc = GPAW(mode={'name': 'pw', 'ecut': 200},
                             nbands=5, basis='dzp', symmetry='off',
                             eigensolver=dict(name='scissors', shifts=shifts),
                             txt=None)
    atoms.get_potential_energy()
    occupied = calc.get_eigenvalues()[:2]
    assert np.ptp(occupied) == pytest.approx(0.98, abs=0.03)
    with pytest.raises(NotImplementedError, match='scissors'):
        calc.diagonalize_full_hamiltonian()
    with pytest.raises(NotImplementedError, match='scissors'):
        atoms.get_stress()
    with pytest.raises(NotImplementedError, match='scissors'):
        atoms.get_forces()
    calc.write('pw.gpw')
    calc = GPAW('pw.gpw', txt=None)
    path = calc.fixed_density(kpts=[[0, 0, 0], [0.23, -0.13, 0.07]],
                              symmetry='off', txt=None)
    assert path.get_eigenvalues()[:2] == pytest.approx(occupied, abs=1e-4)
    ham = path.dft.scf_loop.hamiltonian
    assert isinstance(ham, ScissorsPWHamiltonian)
    ham.update_wave_functions(path.dft.ibzwfs)
    for wfs in path.dft.ibzwfs:
        compare_lcao(wfs, ham, shifts)


def compare_lcao(wfs, ham, shifts):
    """Project the PW correction back into the nonorthogonal AO basis."""
    pw = wfs.psit_nX.desc
    orbitals = pw.atom_centered_functions(
        [s.basis_functions_J for s in wfs.setups], wfs.relpos_ac)
    m = sum(s.nao for s in wfs.setups)
    coefficients = orbitals.empty(m)
    offset = 0
    for a, s in enumerate(wfs.setups):
        coefficients[a][:] = np.eye(m)[:, offset:offset + s.nao]
        offset += s.nao
    phi = pw.zeros(m)
    orbitals.add_to(phi, coefficients)
    # Calculate <phi|S|phi> and <phi|S|psi> independently via PAW overlaps.
    gram = phi.integrate(phi).T.copy()
    rhs = wfs.psit_nX[:2].integrate(phi).T
    for a, p in wfs.pt_aiX.integrate(phi).items():
        left = p.conj() @ wfs.setups[a].dO_ii
        gram += left @ p.T
        rhs += left @ wfs.P_ani[a][:2].T
    c = np.linalg.solve(gram, rhs).T.copy()
    projected = SimpleNamespace(S_MM=Matrix(m, m, data=gram),
                                C_nM=Matrix(2, m, data=c), setups=wfs.setups)
    lcao = MyMatCalc(None, [(v / Ha, c / Ha, n) for v, c, n in shifts])
    h = Matrix(m, m, data=np.zeros_like(gram))
    lcao.add_scissors(projected, h, 2)
    out = pw.zeros(m)
    ham.apply_orbital_dependent(None, None, phi, wfs.spin, out)
    assert out.integrate(phi).T == pytest.approx(h.data, abs=1e-11)


@pytest.mark.serial
def test_scissors_spin():
    """An empty spin channel only sees the unoccupied shift."""
    atoms = Atoms('H', cell=[3, 3, 3], magmoms=[1.0], pbc=True)
    atoms.center()
    atoms.calc = calc = GPAW(
        mode={'name': 'pw', 'ecut': 180}, nbands=3, basis='dzp',
        occupations={'name': 'fermi-dirac', 'width': 0.01,
                     'fixmagmom': True},
        eigensolver=dict(name='scissors', shifts=[(-0.5, 0.5, 1)]),
        txt=None)
    atoms.get_potential_energy()
    ham = calc.dft.scf_loop.hamiltonian
    assert len(ham.duals) == 1
    assert len(ham.blocks) == 2
    k, = ham.duals
    up, down = (ham.blocks[k, s] * Ha for s in (0, 1))
    assert down == pytest.approx(0.5 * np.eye(len(down)))
    assert np.linalg.eigvalsh(up)[0] < -0.4
