"""PDOS tests."""
import pytest

from gpaw import GPAW


def test_li_pdos_pxyz(gpw_files):
    """Test pdos method with and without m."""
    calc = GPAW(gpw_files['bcc_li_pw'],
                parallel=dict(distribute_density=False))
    print(calc)
    dos = calc.dos()
    energies = dos.get_energies(npoints=100)
    p1 = dos.raw_pdos(energies, a=0, l=1)
    p2 = sum(dos.raw_pdos(energies, a=0, l=1, m=m) for m in range(3))
    assert abs(p1 - p2).max() < 1e-7


@pytest.mark.parametrize('soc', [False, True])
def test_pdos_soc(gpw_files, soc):
    """Test pdos with soc."""
    calc = GPAW(gpw_files['bi2i6_pw'])
    dos = calc.dos(soc=soc)
    energies = [-1.0]
    p = dos.raw_pdos(energies, a=0, l=2, width=0.5)
    assert p[0] == pytest.approx(0.026 if soc else 0.0041, abs=0.002)
