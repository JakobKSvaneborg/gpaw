import numpy as np
import pytest

from gpaw import GPAW


@pytest.mark.do
@pytest.mark.parametrize('method', ['loewdin', 'gramschmidt'])
def test_orthonormalizations_lcao(in_tmp_dir, gpw_files, method):
    """
    Test Loewdin and Gram-Schmidt orthonormalization
    of orbitals in LCAO
    :param in_tmp_dir:
    :return:
    """
    calc = GPAW(gpw_files['h3_orthonorm_lcao'], legacy_gpaw=False)
    atoms = calc.atoms
    atoms.calc = calc

    atoms.positions[0] += 0.1
    calc.move_atoms(atoms)
    for wfs in calc.dft.ibzwfs:
        wfs.orthonormalize(type=method)
        c_nm = wfs.C_nM.data
        overlaps = c_nm.conj() @ wfs.S_MM.data @ c_nm.T
        assert overlaps == pytest.approx(np.identity(3), abs=1e-10)
