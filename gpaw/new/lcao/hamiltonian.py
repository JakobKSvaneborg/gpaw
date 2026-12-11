from __future__ import annotations

import numpy as np
from gpaw.core.atom_arrays import (AtomArrays, AtomArraysLayout,
                                   block_diag_product)
from gpaw.core.matrix import Matrix
from gpaw.external import ExternalPotential
from gpaw.lfc import BasisFunctions
from gpaw.new.fd.pot_calc import FDPotentialCalculator
from gpaw.new.hamiltonian import Hamiltonian
from gpaw.new.lcao.ibzwfs import LCAOIBZWaveFunctions
from gpaw.new.lcao.wave_functions import LCAOWaveFunctions
from gpaw.typing import Array3D
from gpaw.utilities import unpack_hermitian


class HamiltonianMatrixCalculator:
    def calculate_matrix(self,
                         wfs: LCAOWaveFunctions) -> Matrix:
        raise NotImplementedError


class CollinearHamiltonianMatrixCalculator(HamiltonianMatrixCalculator):
    def __init__(self,
                 V_sxMM: list[np.ndarray],
                 dH_asii: AtomArrays,
                 basis: BasisFunctions,
                 include_kinetic: bool = True):
        self.V_sxMM = V_sxMM
        self.dH_asii = dH_asii
        self.basis = basis
        self.include_kinetic = include_kinetic

    def calculate_matrix(self,
                         wfs: LCAOWaveFunctions) -> Matrix:
        if self.include_kinetic:
            return self._calculate_matrix_with_kinetic(wfs)
        return self._calculate_matrix_without_kinetic(wfs)

    def _calculate_potential_matrix(self,
                                    wfs: LCAOWaveFunctions,
                                    V_xMM: Array3D) -> Matrix:
        data = V_xMM[0]
        _, M = data.shape
        if wfs.dtype == complex:
            data = data.astype(complex)
        V_MM = Matrix(M, M, data=data, dist=(wfs.band_comm, -1, 1))
        if wfs.dtype == complex:
            phase_x = np.exp(-2j * np.pi *
                             self.basis.sdisp_xc[1:] @ wfs.kpt_c)
            xp = V_MM.xp
            V_MM.data += xp.einsum('x, xMN -> MN',
                                   xp.asarray(2 * phase_x), V_xMM[1:],
                                   optimize=True)
        return V_MM

    def _calculate_matrix_without_kinetic(self,
                                          wfs: LCAOWaveFunctions,
                                          V_xMM: Array3D = None,
                                          dH_aii: AtomArrays | None = None
                                          ) -> Matrix:
        if V_xMM is None:
            V_xMM = self.V_sxMM[wfs.spin]

        if dH_aii is None:
            dH_aii = self.dH_asii[:, wfs.spin]

        V_MM = self._calculate_potential_matrix(wfs, V_xMM)

        block_diag_product(wfs.P_aMi, dH_aii, V_MM)

        return V_MM

    def _calculate_matrix_with_kinetic(self,
                                       wfs: LCAOWaveFunctions) -> Matrix:
        H_MM = self._calculate_matrix_without_kinetic(wfs)
        H_MM.data += wfs.T_MM.data

        wfs.domain_comm.sum(H_MM.data, 0)

        if wfs.domain_comm.rank == 0:
            if wfs.dtype == complex:
                H_MM.add_hermitian_conjugate(scale=0.5)
            else:
                H_MM.tril2full()
        return H_MM


class NonCollinearHamiltonianMatrixCalculator(HamiltonianMatrixCalculator):
    def __init__(self, matcalc: CollinearHamiltonianMatrixCalculator):
        self.matcalc = matcalc

    def calculate_matrix(self,
                         wfs: LCAOWaveFunctions) -> Matrix:
        V_sMM = [
            self.matcalc._calculate_matrix_without_kinetic(
                wfs, V_xMM, self.matcalc.dH_asii[:, s])
            for s, V_xMM in enumerate(self.matcalc.V_sxMM)]

        V_sMM[0] += wfs.T_MM

        # assert wfs.domain_comm.size == 1
        assert wfs.band_comm.size == 1

        for V_MM in V_sMM:
            wfs.domain_comm.sum(V_MM.data, 0)

            if wfs.domain_comm.rank == 0:
                if wfs.dtype == complex:
                    V_MM.add_hermitian_conjugate(scale=0.5)
                else:
                    V_MM.tril2full()

        _, M = V_MM.shape
        v_MM, x_MM, y_MM, z_MM = (V_MM.data for V_MM in V_sMM)
        H_sMsM = Matrix(2 * M, 2 * M, dtype=complex, dist=(wfs.band_comm,))
        H_sMsM.data[:M, :M] = v_MM + z_MM
        H_sMsM.data[:M, M:] = x_MM + 1j * y_MM
        H_sMsM.data[M:, :M] = x_MM - 1j * y_MM
        H_sMsM.data[M:, M:] = v_MM - z_MM
        return H_sMsM


class LCAOHamiltonian(Hamiltonian):
    def __init__(self,
                 basis: BasisFunctions):
        self.basis = basis

    def move(self, relpos_ac) -> None:
        """Update the Hamiltonian basis when atoms move"""
        self.basis.set_positions(relpos_ac)

    def create_hamiltonian_matrix_calculator(self,
                                             potential
                                             ) -> HamiltonianMatrixCalculator:
        V_sxMM = [self.basis.calculate_potential_matrices(vt_R.data)
                  for vt_R in potential.vt_sR]

        dH_asii = potential.dH_asii
        matcalc = CollinearHamiltonianMatrixCalculator(V_sxMM, dH_asii,
                                                       self.basis,
                                                       include_kinetic=True)
        if len(V_sxMM) < 4:
            return matcalc

        return NonCollinearHamiltonianMatrixCalculator(matcalc)

    def calculate_kinetic_energy(self, wfs, skip_sum=False):
        """
        Calculate kinetic energy directly with the operator
        """

        e_kin = 0.0
        f = wfs.myocc_n > 1e-10
        x_nn = np.dot(wfs.C_nM.data[f],
                      np.dot(wfs.T_MM.data.conj(),
                             wfs.C_nM.data[f].T.conj())).real
        k = 2 * (1 / wfs.nspins) * wfs.weight
        e_kin += np.einsum('i,ii->', k * wfs.myocc_n[f], x_nn)

        if not skip_sum:
            raise NotImplementedError

        return e_kin


class LCAOKickHamiltonian(LCAOHamiltonian):

    def __init__(self,
                 basis: BasisFunctions,
                 ibzwfs: LCAOIBZWaveFunctions,
                 ext: ExternalPotential,
                 pot_calc: FDPotentialCalculator):
        """ Factory class for creating a Hamiltonian-like object
        representing a potential kick """
        super().__init__(basis=basis)

        vext_r = pot_calc.vbar_r.new()
        finegd = vext_r.desc._gd

        vext_r.data = ext.get_potential(finegd)
        vext_R = pot_calc.restrict(vext_r)

        self.nspins = ibzwfs.nspins

        V_MM = self.basis.calculate_potential_matrices(vext_R.data)

        W_aL = pot_calc.ghat_aLr.integrate(vext_r)

        assert ibzwfs.ibz.bz.gamma_only

        self.V_sxMM = [V_MM for s in range(self.nspins)]

        setup_a = ibzwfs._wfs_u[0].setups
        self.dH_asii = AtomArraysLayout(
            [(setup.ni, setup.ni) for setup in setup_a],
            atomdist=W_aL.layout.atomdist).empty(self.nspins)
        for a, W_L in W_aL.items():
            dH_ii = unpack_hermitian(setup_a[a].Delta_pL @ W_L)
            self.dH_asii[a][:] = dH_ii

    def create_hamiltonian_matrix_calculator(self,
                                             potential
                                             ) -> HamiltonianMatrixCalculator:
        # The supplied potential is ignored.
        # We are kicking with the potential stored by the init
        return CollinearHamiltonianMatrixCalculator(self.V_sxMM, self.dH_asii,
                                                    self.basis,
                                                    include_kinetic=False)
