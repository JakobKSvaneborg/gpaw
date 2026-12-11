import numpy as np
import pytest

from gpaw.directmin.tools import excite
from gpaw.mom import prepare_mom_calculation
from gpaw.new.lcao.dir_opt import DirOptLCAO


@pytest.mark.mom
@pytest.mark.do
def test_mom_directopt_lcao(in_tmp_dir, gpw_files, monkeypatch):
    calc = gpw_files.h2o_mom_do_lcao(legacy_gpaw=False)
    H2O = calc.atoms
    H2O.calc = calc

    f_sn = excite(calc, 0, 0, spin=(0, 0))
    eigensolver = {'name': 'etdm-lcao',
                   'excited_state': True,
                   'linesearch_algo': {'name': 'max-step', 'max_step': 0.2}}
    calc.dft.change(eigensolver=eigensolver)
    prepare_mom_calculation(calc, H2O, f_sn)
    check_mom = DirOptLCAO.check_mom
    rotated = False
    restarts = []

    def rotate_homo_lumo(ctx=None):
        nonlocal rotated
        angle = 70
        iters = calc.get_number_of_iterations()
        if iters == 3 and not rotated:
            C_M_old = calc.wfs.kpt_u[0].C_nM.copy()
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

            solver = calc.dft.scf_loop.eigensolver
            solver.update_ref_orbitals(calc.dft.ibzwfs, force=True)
            rotated = True

    def check_restart(solver, *args):
        result = check_mom(solver, *args)
        if result:
            assert rotated
            restarts.append(calc.get_number_of_iterations())
        return result

    monkeypatch.setattr(DirOptLCAO, 'check_mom', check_restart)
    calc.hooks['scf_step'] = rotate_homo_lumo
    e = H2O.get_potential_energy()

    assert rotated
    assert restarts == [4]
    for spin in range(2):
        np.testing.assert_allclose(calc.get_occupation_numbers(spin=spin),
                                   f_sn[spin], rtol=0.0, atol=1.0e-12)
    assert e == pytest.approx(-4.854496813259008, abs=1.0e-4)
