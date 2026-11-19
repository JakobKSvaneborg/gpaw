import numpy as np
import pytest

from gpaw import restart
from gpaw.directmin.tools import excite
from gpaw.mom import prepare_mom_calculation


@pytest.mark.mom
@pytest.mark.do
@pytest.mark.parametrize('legacy_gpaw', [False, True], ids=['new', 'old'])
def test_mom_directopt_lcao_forces(in_tmp_dir, gpw_files, legacy_gpaw):
    delta = 0.01
    calc = gpw_files.co_mom_do_lcao_forces(legacy_gpaw=legacy_gpaw)
    atoms = calc.atoms
    atoms.calc = calc

    f_sn = excite(calc, 0, 0, spin=(0, 0))

    eigensolver = {'name': 'etdm-lcao',
                  'excited_state': True,
                  'representation': 'u-invar',
                  'matrix_exp': 'egdecomp-u-invar',
                  'linesearch_algo': {'name': 'max-step', 'max_step': 0.2}}
    if legacy_gpaw:
        calc.set(eigensolver=eigensolver)
    else:
        calc.dft.change(eigensolver=eigensolver)
    mom = prepare_mom_calculation(calc, atoms, f_sn)
    F = atoms.get_forces()

    # Test overlaps
    mom.initialize_reference_orbitals()
    for kpt in mom.wfs.kpt_u:
        f_n = calc.get_occupation_numbers(spin=kpt.s)
        P = mom.calculate_weights(kpt, 1.0)
        assert (np.allclose(P, f_n))

    calc.write('co.gpw', mode='all')

    # Exercise fixed occupations and no update of numbers in OccupationsMOM
    atoms, calc = restart('co.gpw', txt='-', legacy_gpaw=legacy_gpaw)
    e0 = atoms.get_potential_energy()
    f_sn = [calc.get_occupation_numbers(spin=spin).copy()
            for spin in range(calc.get_number_of_spins())]
    for i in [True, False]:
        mom = prepare_mom_calculation(calc, atoms, f_sn,
                                      use_fixed_occupations=i,
                                      update_numbers=i)
        e1 = atoms.get_potential_energy()
        for spin in range(calc.get_number_of_spins()):
            if i:
                f_n = calc.get_occupation_numbers(spin=spin)
                assert (np.allclose(f_sn[spin], f_n))
            assert (np.allclose(f_sn[spin], mom.numbers[spin]))
        assert e0 == pytest.approx(e1, abs=1e-2)

    positions = atoms.positions.copy()
    E = []
    for i in [-1, 1]:
        p = positions.copy()
        p[0, 2] -= delta / 2. * i
        p[1, 2] += delta / 2. * i
        atoms.set_positions(p)
        energy = atoms.get_potential_energy()

        # Restarting rebuilds the Hamiltonian and wave-function bases.
        reference_atoms, _ = restart('co.gpw', txt='-',
                                     legacy_gpaw=legacy_gpaw)
        reference_atoms.set_positions(p)
        reference_energy = reference_atoms.get_potential_energy()
        assert energy == pytest.approx(reference_energy, abs=1e-5)
        E.append(energy)

    f = np.sqrt(((F[1, :] - F[0, :])**2).sum()) * 0.5
    fnum = (E[0] - E[1]) / (2. * delta)     # central difference

    print(fnum)
    assert fnum == pytest.approx(12.407162321236331, abs=0.01)
    assert f == pytest.approx(fnum, abs=0.1)
