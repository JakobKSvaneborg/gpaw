import numpy as np
import pytest

from gpaw.directmin.tools import excite
from gpaw.mom import prepare_mom_calculation


@pytest.mark.mom
@pytest.mark.do
def test_mom_directopt_lcao_spinpaired(in_tmp_dir, gpw_files):
    calc = gpw_files.c2h4_do_lcao(legacy_gpaw=False)
    atoms = calc.atoms
    atoms.calc = calc
    ground_energy = atoms.get_potential_energy()
    assert ground_energy == pytest.approx(-27.156430997650244, abs=1.0e-4)

    f_sn = excite(calc, 0, 0, spin=(0, 0))
    f_sn[0] /= 2

    eigensolver = {'name': 'etdm-lcao',
                   'excited_state': True,
                   'linesearch_algo': {'name': 'max-step', 'max_step': 0.2}}
    calc.dft.change(eigensolver=eigensolver)
    prepare_mom_calculation(calc, atoms, f_sn)
    e = atoms.get_potential_energy()

    # Check the spin-paired occupation pattern and the excited-state energy.
    np.testing.assert_allclose(
        calc.get_occupation_numbers(), 2.0 * f_sn[0], rtol=0.0, atol=1.0e-12)
    assert e == pytest.approx(-21.38257404436053, abs=1.0e-4)
