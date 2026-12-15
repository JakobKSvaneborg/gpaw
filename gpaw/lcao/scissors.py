"""Scissors operator for LCAO."""
from __future__ import annotations

import numpy as np
from ase.units import Ha
from typing import Any

from gpaw.core.matrix import Matrix
from gpaw.dft import DFT
from gpaw.lcao.eigensolver import DirectLCAO
from gpaw.new.lcao.eigensolver import LCAOEigensolver
from gpaw.new.symmetry import Symmetries


def non_self_consistent_scissors_shift(
        shifts: dict[int, list[float]],
        dft: DFT) -> np.ndarray:
    """Apply non self-consistent scissors shift.

    Return eigenvalues as a::

      (nspins, nibzkpts, nbands)

    shaped ndarray in eV units.

    The *shifts* are given as a dictonary of tuples where the
    key is the same as the tag of the atoms to be affected
    (energy shifts in eV)::

        {0: (<shift for occupied states>,
          <shift for unoccupied states>),
         ...}

    Here we open a gap for states on atoms with tag 1::

      eig_skM = non_self_consistent_scissors_shift(
          {1: (-0.5, 0.5)}
          dft)
    """
    if not all(type(k) is int for k in shifts):
        raise TypeError("All dictonary keys must be of type int")
    ibzwfs = dft.ibzwfs
    check_symmetries(ibzwfs.ibz.symmetries, shifts, dft.atoms.get_tags())
    shifts = {k: [homo / Ha, lumo / Ha]
              for k, (homo, lumo) in shifts.items()}
    matcalc = dft.scf_loop.hamiltonian.create_hamiltonian_matrix_calculator(
        dft.potential)
    matcalc = MyMatCalc(matcalc, shifts, dft.atoms.get_tags())
    eig_skn = np.zeros((ibzwfs.nspins, len(ibzwfs.ibz), ibzwfs.nbands))
    for wfs in ibzwfs:
        H_MM = matcalc.calculate_matrix(wfs)
        eig_M = H_MM.eighl(wfs.L_MM, wfs.domain_comm)
        eig_skn[wfs.spin, wfs.k] = eig_M[:ibzwfs.nbands]
    ibzwfs.kpt_comm.sum(eig_skn)
    return eig_skn * Ha


def check_symmetries(symmetries: Symmetries,
                     shifts: dict[Any, list[float]],
                     tags) -> None:
    """Make sure shifts don't break any symmetries.

    >>> from gpaw.new.symmetry import create_symmetries_object
    >>> from ase import Atoms
    >>> atoms = Atoms('HH', [(0, 0, 1), (0, 0, -1)], cell=[3]*3, tags=[0, 1])
    >>> sym = create_symmetries_object(atoms)
    >>> check_symmetries(sym, {0: [1.0, 1.0]}, atoms.get_tags())
    Traceback (most recent call last):
        ...
    ValueError: A symmetry maps atom 0 onto atom 1,
    but those atoms have different scissors shifts
    """
    b_sa = symmetries.atommap_sa
    shift_a = np.asarray([(0, 0)] * len(tags))
    for tag, values in shifts.items():
        shift_a[tags == tag] = values
    for b_a in b_sa:
        for a, b in enumerate(b_a):
            if not np.allclose(shift_a[a], shift_a[b]):
                raise ValueError(f'A symmetry maps atom {a} onto atom {b},\n'
                                 'but those atoms have different '
                                 'scissors shifts')


class ScissorsLCAOEigensolver(LCAOEigensolver):
    def __init__(self,
                 basis,
                 shifts: dict[int, list[float]],
                 tags: list[int],
                 symmetries: Symmetries):
        """Scissors-operator eigensolver."""
        if not all(type(k) is int for k in shifts):
            raise TypeError("All dictonary keys must be of type int")
        check_symmetries(symmetries, shifts, tags)
        super().__init__(basis)
        self.shifts = {k: [homo / Ha, lumo / Ha]
                       for k, (homo, lumo) in shifts.items()}
        self.tags = tags

    def iterate(self,
                ibzwfs,
                density,
                potential,
                hamiltonian,
                pot_calc=None,
                energies=None):  # -> tuple[float, DFTEnergies]:
        eps_error, _, energies = \
            super().iterate(ibzwfs, density, potential,
                            hamiltonian, pot_calc, energies)
        if ibzwfs._wfs_u[0]._occ_n is None:
            wfs_error = np.nan
        else:
            wfs_error = 0.0
        return eps_error, wfs_error, energies

    def iterate1(self,
                 wfs,
                 weight_n,
                 matrix_calculator):
        super().iterate1(wfs, weight_n,
                         MyMatCalc(matrix_calculator, self.shifts, self.tags))

    def __repr__(self):
        txt = DirectLCAO.__repr__(self)
        txt += '\n    Scissors operators:\n'
        for tag, (homo, lumo) in self.shifts.items():
            n_atoms = sum(self.tags == tag)
            txt += (f'    {n_atoms} atoms tagged: {tag}: '
                    f'VB: {homo * Ha:+.3f} eV, '
                    f'CB: {lumo * Ha:+.3f} eV\n')
        return txt


class MyMatCalc:
    def __init__(self, matcalc, shifts, tags):
        self.matcalc = matcalc
        self.shifts = shifts
        self.tags = tags

    def calculate_matrix(self, wfs):
        H_MM = self.matcalc.calculate_matrix(wfs)

        try:
            nocc = int(round(wfs.occ_n.sum()))
        except ValueError:
            return H_MM

        self.add_scissors(wfs, H_MM, nocc)
        return H_MM

    def add_scissors(self, wfs, H_MM, nocc):
        ''' Serial implementation for readability:
        C_nM = wfs.C_nM.data
        S_MM = wfs.S_MM.data

        # Find Z=S^(1/2):
        e_N, U_MN = np.linalg.eigh(S_MM)
        # We now have: S_MM @ U_MN = U_MN @ diag(e_N)
        Z_MM = U_MN @ (e_N[np.newaxis]**0.5 * U_MN).T.conj()

        # Density matrix:
        A_nM = C_nM[:nocc].conj() @ Z_MM
        R_MM = A_nM.conj().T @ A_nM

        nao_a = np.array([setup.nao for setup in wfs.setups])
        a_M = np.repeat(np.arange(len(nao_a)), nao_a)
        tag_M = self.tags[a_M]

        for tag, (homo, lumo) in self.shifts.items():
            M_m = np.flatnonzero(tag_M == tag)
            if len(M_m) == 0:
                continue

            H_MM.data += Z_MM[:, M_m] @ \
                ((homo - lumo) * R_MM[M_m, M_m] + np.eye(len(M_m) * lumo) \
                @ Z_MM.conj().T[M_m, :]

        return H_MM
        '''

        # Parallel implementation:
        U_NM = wfs.S_MM.copy()

        C_nM = wfs.C_nM
        comm = wfs.C_nM.dist.comm
        dist = (comm, comm.size, 1)

        M = C_nM.shape[1]
        C0_nM = C_nM.gather()
        C1_nM = Matrix(nocc, M, dtype=C_nM.dtype, dist=(comm, 1, 1))
        if comm.rank == 0:
            C1_nM.data[:] = C0_nM.data[:nocc, :]
        C_nM = C1_nM.new(dist=dist)
        C1_nM.redist(C_nM)

        # Find Z=S^(1/2):
        e_N = U_NM.eigh()
        e_NM = U_NM.copy()
        # We now have: S_MM @ U_MN = U_MN @ diag(e_N)

        # Next: Z_MM = U_MN @ (e_N[np.newaxis]**0.5 * U_MN).T.conj()
        n1, n2 = U_NM.dist.my_row_range()
        e_NM.data *= e_N[n1:n2, None]**0.5
        e_NM.complex_conjugate()
        Z_MM = U_NM.multiply(e_NM, opa='T')

        # Density matrix:
        C_nM.complex_conjugate()
        Q_nM = C_nM.multiply(Z_MM, opb='C')

        n = Q_nM.shape[0]

        nao_a = np.array([setup.nao for setup in wfs.setups])
        a_M = np.repeat(np.arange(len(nao_a)), nao_a)
        tag_M = self.tags[a_M]

        for tag, (homo, lumo) in self.shifts.items():
            M_m = np.flatnonzero(tag_M == tag)
            if len(M_m) == 0:
                continue

            A_Mm = Matrix(M, len(M_m), dtype=Z_MM.dtype, dist=dist)
            A_Mm.data[:] = Z_MM.data[:, M_m]
            Q_nm = Matrix(n, len(M_m), dtype=Q_nM.dtype, dist=dist)
            Q_nm.data[:] = Q_nM.data[:, M_m]

            Q2_nm = Q_nm.copy()
            Q2_nm.complex_conjugate()

            R_mm = Q2_nm.multiply(Q_nm, opa='T')
            R_mm.data *= (homo - lumo)
            R_mm.add_to_diagonal(lumo)
            B_mM = R_mm.multiply(A_Mm, opb='C')
            A_Mm.multiply(B_mM, beta=1.0, out=H_MM)

        return H_MM
