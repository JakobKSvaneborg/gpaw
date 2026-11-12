import numpy as np
import pytest
from ase import Atoms

from gpaw.dft import DFT
from gpaw.mom import prepare_mom_calculation
from gpaw.new.etdm.tools import excite


def h2o_maker(vacuum, t=np.pi / 180 * 104.51, eps=0, **kwargs):
    d = 0.9575
    atoms = Atoms('OH2',
                  positions=[(0, 0, 0),
                             (d + eps, 0, 0),
                             (d * np.cos(t), d * np.sin(t), 0)], **kwargs)
    atoms.center(vacuum=vacuum)
    return atoms


@pytest.mark.do
@pytest.mark.mom
@pytest.mark.parametrize('update_numbers', [True, False])
def test_h2o(monkeypatch, update_numbers):
    """Force a MOM assignment change after several optimization steps."""
    atoms = h2o_maker(vacuum=5.0)
    eigensolver = {'name': 'etdm-lcao',
                  'representation': 'full',
                  'matrix_exp': 'egdecomp',
                  'searchdir_algo': 'LSR1P',
                  'linesearch_algo': {'name': 'max-step', 'max_step': 0.2}}
    dft = DFT(atoms, mode={'name': 'lcao'}, basis='dzp', spinpol=True,
              nbands='nao', symmetry='off', eigensolver=eigensolver,
              occupations={'name': 'fixed-uniform'},
              mixer={'backend': 'no-mixing'},
              convergence={'density': 1e-5}, maxiter=100,
              converge=False, txt=None)
    ground_calc = dft.ase_calculator()
    atoms.calc = ground_calc
    atoms.get_potential_energy()
    f_sn = np.asarray(excite(ground_calc, 0, 0, spin=(0, 0)))

    dft.change(eigensolver=dict(eigensolver, excited_state=True))
    atoms.calc = dft.ase_calculator()
    mom = prepare_mom_calculation(atoms.calc, atoms, f_sn,
                                  update_numbers=update_numbers)
    solver = dft.scf_loop.eigensolver
    update_occupations = mom.update_occupations
    check_mom = solver.check_mom
    swapped = False
    restarts = []

    def force_assignment_change():
        nonlocal swapped
        force = (not swapped and hasattr(solver, 'etdm') and
                 solver.etdm.searchdir_algo.local_iter >= 3)
        if force:
            wfs = next(iter(dft.ibzwfs))
            occupied = np.flatnonzero(wfs.occ_n > 1e-10)[-1]
            unoccupied = np.flatnonzero(wfs.occ_n <= 1e-10)[0]
            indices = [occupied, unoccupied]
            wfs.C_nM.data[indices] = wfs.C_nM.data[indices[::-1]]
            wfs._P_ani = None
            swapped = True

        numbers = update_occupations()
        if force:
            assert numbers[wfs.spin, occupied] == 0.0
            assert numbers[wfs.spin, unoccupied] == 1.0
        return numbers

    def check_restart(*args):
        result = check_mom(*args)
        if result is not None:
            restarts.append(dft.scf_loop.niter)
            assert swapped
            assert solver.etdm.searchdir_algo.local_iter == 0
            assert not solver.precond
            for a_x in solver.etdm.a_u.a_ux:
                np.testing.assert_array_equal(a_x, 0.0)
        return result

    monkeypatch.setattr(mom, 'update_occupations', force_assignment_change)
    monkeypatch.setattr(solver, 'check_mom', check_restart)
    energy = atoms.get_potential_energy()

    assert swapped
    assert len(restarts) == 1
    assert energy == pytest.approx(-5.0919124258, abs=1e-4)
    if update_numbers:
        for spin in range(2):
            np.testing.assert_array_equal(
                mom.numbers[spin], atoms.calc.get_occupation_numbers(spin=spin))
    else:
        np.testing.assert_array_equal(mom.numbers, f_sn)

