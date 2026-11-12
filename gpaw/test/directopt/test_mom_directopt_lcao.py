import numpy as np
import pytest

from gpaw.directmin.etdm_lcao import LCAOETDM
from gpaw.directmin.tools import excite, rotate_orbitals
from gpaw.mom import prepare_mom_calculation
from gpaw.new.lcao.dir_opt import DirOptLCAO


@pytest.mark.mom
@pytest.mark.do
@pytest.mark.parametrize('legacy_gpaw', [False, True], ids=['new', 'old'])
def test_mom_directopt_lcao(in_tmp_dir, gpw_files, legacy_gpaw, monkeypatch):
    calc = gpw_files.h2o_mom_do_lcao(legacy_gpaw=legacy_gpaw)
    H2O = calc.atoms
    H2O.calc = calc

    f_sn = excite(calc, 0, 0, spin=(0, 0))
    eigensolver = {'name': 'etdm-lcao',
                  'excited_state': True,
                  'linesearch_algo': {'name': 'max-step', 'max_step': 0.2}}
    if legacy_gpaw:
        calc.set(eigensolver=eigensolver)
    else:
        calc.dft.change(eigensolver=eigensolver)
    prepare_mom_calculation(calc, H2O, f_sn)
    solver_class = LCAOETDM if legacy_gpaw else DirOptLCAO
    check_mom = solver_class.check_mom
    rotated = False
    restarts = []

    def rotate_homo_lumo(ctx=None):
        nonlocal rotated
        angle = 70
        iters = calc.get_number_of_iterations()
        if iters == 3 and not rotated:
            C_M_old = calc.wfs.kpt_u[0].C_nM.copy()
            if legacy_gpaw:
                # Exercise the legacy orbital-rotation helper.
                rotate_orbitals(calc.wfs.eigensolver, calc.wfs,
                                [[3, 4]], [angle], [0])
            else:
                wfs = next(iter(calc.dft.ibzwfs))
                theta = np.deg2rad(angle)
                rotation = np.array([[np.cos(theta), np.sin(theta)],
                                     [-np.sin(theta), np.cos(theta)]])
                wfs.C_nM.data[[3, 4]] = rotation @ C_M_old[[3, 4]]
                wfs._P_ani = None
            angle *= np.pi / 180.0
            C_M_new = np.cos(angle) * C_M_old[3] + np.sin(angle) * C_M_old[4]
            assert calc.wfs.kpt_u[0].C_nM[3] == \
                   pytest.approx(C_M_new, abs=1e-4)

            if legacy_gpaw:
                solver = calc.wfs.eigensolver
                counter = solver.update_ref_orbs_counter
                solver.update_ref_orbs_counter = iters + 1
                solver.update_ref_orbitals(calc.wfs, calc.hamiltonian,
                                          calc.density)
                solver.update_ref_orbs_counter = counter
            else:
                solver = calc.dft.scf_loop.eigensolver
                solver.update_ref_orbitals(calc.dft.ibzwfs, force=True)
            rotated = True

    def check_restart(solver, *args):
        result = check_mom(solver, *args)
        if result:
            assert rotated
            restarts.append(calc.get_number_of_iterations())
        return result

    monkeypatch.setattr(solver_class, 'check_mom', check_restart)
    if legacy_gpaw:
        calc.attach(rotate_homo_lumo, 1)
    else:
        calc.hooks['scf_step'] = rotate_homo_lumo
    e = H2O.get_potential_energy()

    assert rotated
    assert restarts == [4]
    for spin in range(2):
        np.testing.assert_allclose(calc.get_occupation_numbers(spin=spin),
                                   f_sn[spin], rtol=0.0, atol=1.0e-12)
    assert e == pytest.approx(-4.854496813259008, abs=1.0e-4)
