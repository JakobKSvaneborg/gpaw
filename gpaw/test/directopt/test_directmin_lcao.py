from collections.abc import Callable, Collection
from typing import NamedTuple

import numpy as np
import pytest

from gpaw import restart
from gpaw.directmin.etdm_lcao import LCAOETDM
from gpaw.typing import RNG


@pytest.mark.do
@pytest.mark.parametrize('legacy_gpaw', [False, True], ids=['new', 'old'])
def test_directmin_lcao(in_tmp_dir, gpw_files, legacy_gpaw):
    """
    test exponential transformation
    direct minimization method for KS-DFT in LCAO
    :param in_tmp_dir:
    :return:
    """

    class NiterCheck(NamedTuple):
        assertion: str
        func: Callable[[int], bool]

    is_approx_3 = NiterCheck('niter ~ 3',
                             lambda niter: niter == pytest.approx(3, abs=1))
    is_le_12 = NiterCheck('niter <= 12', lambda niter: niter <= 12)

    def check_niter(niter: int, check: NiterCheck) -> None:
        assert check.func(niter), f'failed {check.assertion} (niter = {niter})'

    linesearch_algo = {'name': 'max-step', 'max_step': 0.2}
    calc = gpw_files.h2o_do_lcao(
        legacy_gpaw=legacy_gpaw,
        convergence={'density': 1.0e-4},
        eigensolver={'name': 'etdm-lcao', 'linesearch_algo': linesearch_algo})
    H2O = calc.atoms
    H2O.calc = calc
    e = H2O.get_potential_energy()
    f = H2O.get_forces()

    target_pot_en = -13.643156256566218
    abs_force_tol, abs_en_tol = 1e-2, 1.0e-4
    assert e == pytest.approx(target_pot_en, abs=abs_en_tol)

    f2 = np.array([[-1.11463, -1.23723, 0.0],
                   [1.35791, 0.00827, 0.0],
                   [-0.34423, 1.33207, 0.0]])
    assert f2 == pytest.approx(f, abs=abs_force_tol)

    if legacy_gpaw:
        # The explicit density-matrix force path is only available in old GPAW.
        for use_rho in [0, 1]:
            if use_rho:
                for kpt in calc.wfs.kpt_u:
                    kpt.rho_MM = calc.wfs.calculate_density_matrix(kpt.f_n,
                                                                   kpt.C_nM)
            f = H2O.get_forces()
            H2O.calc.results.pop('forces')

            assert f2 == pytest.approx(f, abs=abs_force_tol)

    calc.write('h2o.gpw', mode='all')
    H2O, calc = restart('h2o.gpw', txt='-', legacy_gpaw=legacy_gpaw)
    H2O.positions += 1.0e-6
    f3 = H2O.get_forces()
    niter = calc.get_number_of_iterations()

    check_niter(niter, is_approx_3)
    assert f2 == pytest.approx(f3, abs=abs_force_tol)

    if legacy_gpaw:
        # Test legacy orbital randomization and matrix-exponential options.
        lcaoetdm_kwargs = dict(representation='u-invar',
                              matrix_exp='egdecomp-u-invar',
                              need_init_orbs=False,
                              linesearch_algo=linesearch_algo)
        lcaoetdm_rand_and_niter_checks: Collection[
            tuple[RNG | None, NiterCheck]
        ] = [(None, is_approx_3),
             (np.random.default_rng(8), is_le_12)]

        for randomize, check in lcaoetdm_rand_and_niter_checks:
            calc.set(eigensolver=LCAOETDM(randomizeorbitals=randomize,
                                         **lcaoetdm_kwargs))
            e = H2O.get_potential_energy()
            niter = calc.get_number_of_iterations()
            check_niter(niter, check)
            assert e == pytest.approx(target_pot_en, abs=abs_en_tol)

