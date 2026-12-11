import numpy as np
import pytest

from gpaw import GPAW
from gpaw.new.etdm.tools import sort_orbitals_according_to_energies
from gpaw.new.lcao.derivatives import DerivativesNew


@pytest.mark.parametrize('eps', [1e-7, 1e-9])
@pytest.mark.do
def test_hess_numerically_lcao(in_tmp_dir, gpw_files, eps):
    """
    Test complex numerical Hessian
    w.r.t rotation parameters in LCAO

    :param in_tmp_dir:
    :return:
    """

    calc = GPAW(gpw_files['h_hess_num_lcao'])
    eigensolver = calc._dft.scf_loop.eigensolver
    ibzwfs = calc.wfs.ibzwfs
    hamiltonian = calc.wfs.hamiltonian

    eigensolver.initialize(ibzwfs, calc._dft.density,
                           calc._dft.potential,
                           hamiltonian,
                           calc._dft.pot_calc)

    numder = DerivativesNew(eigensolver, eps=eps)

    hess_n = numder.get_numerical_derivatives(
        eigensolver,
        what2calc='hessian'
    )

    hess_a = numder.get_analytical_derivatives(
        eigensolver,
        what2calc='hessian'
    )

    hess_nt = np.asarray([[1.32720630e+00, -1.93947467e-11],
                         [3.95786680e-09, 1.14599176e+00]])
    assert hess_n == pytest.approx(hess_nt, abs=1e-4)
    assert hess_a == pytest.approx(hess_nt, abs=0.2)

    # Rotate the orbitals, get the canonical orbitals sorted according
    # to the energies and use them as reference orbitals
    objfunc = eigensolver.objfunc
    objfunc.a_vec_u = [
        np.array([np.sqrt(2) * np.pi / 4.0 + 1.0j * np.sqrt(2) * np.pi / 4.0])]
    objfunc.energy
    for wfs in ibzwfs:
        eigensolver.update_to_canonical_orbitals(wfs, hamiltonian,
                                                 objfunc.potential)
    sort_orbitals_according_to_energies(hamiltonian, ibzwfs)
    eigensolver.update_ref_orbitals(ibzwfs, force=True)

    numder = DerivativesNew(eigensolver, eps=eps)

    hess_n = numder.get_numerical_derivatives(
        eigensolver,
        what2calc='hessian'
    )

    hess_a = numder.get_analytical_derivatives(
        eigensolver,
        what2calc='hessian'
    )

    hess_nt = np.asarray([[-1.08209601e+00, -1.11022302e-09],
                         [8.50014503e-10, -9.37664521e-01]])
    assert hess_n == pytest.approx(hess_nt, abs=1e-4)
    assert hess_a == pytest.approx(hess_nt, abs=0.2)
