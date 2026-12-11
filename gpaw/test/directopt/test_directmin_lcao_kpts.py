import pytest
from ase.build import bulk

from gpaw import GPAW


@pytest.mark.do
def test_directmin_lcao_kpts(in_tmp_dir):
    """Direct optimization in LCAO with several k-points gives the same
    energy as the standard LCAO eigensolver."""

    energies = []
    for extra in [{},
                  {'eigensolver': {'name': 'etdm-lcao'},
                   'mixer': {'backend': 'no-mixing'}}]:
        atoms = bulk('Si', 'diamond', a=5.43)
        atoms.calc = GPAW(mode='lcao', basis='sz(dzp)', h=0.25, xc='LDA',
                          kpts=(2, 2, 2), nbands='nao',
                          occupations={'name': 'fixed-uniform'},
                          txt='-', legacy_gpaw=False, **extra)
        energies.append(atoms.get_potential_energy())

    assert energies[1] == pytest.approx(energies[0], abs=0.01)
