from gpaw.new.etdm.objfunc_etdm import ObjectiveFunctionETDM
from gpaw.new.etdm.tools import get_ndim
from gpaw.new.ibzwfs import IBZWaveFunctions
import numpy as np


class LCAOObjectiveFunction(ObjectiveFunctionETDM):

    def __init__(self,
                 ibzwfs: IBZWaveFunctions,
                 ref_orbitals,
                 representation: str,
                 matrix_exp: str,
                 mixer):

        self.ibzwfs = ibzwfs
        # Reference orbitals: the orbitals are C = exp(A) C_ref
        self.ref_orbitals = ref_orbitals
        self._representation = representation
        ndim = get_ndim(ibzwfs)
        dtype = self.ibzwfs.dtype
        occ_un = [wfs.occ_n for wfs in ibzwfs]
        self.matrix_exp = matrix_exp
        self.use_egdecomp = self.matrix_exp == 'egdecomp'
        self.mixer = mixer

        # exp(A) is computed on domain rank 0 and broadcast (as in GPAW old)
        super().__init__(ndim, occ_un, dtype, self._representation,
                         self.matrix_exp, comm=ibzwfs.domain_comm)

        # initialize stored values
        self._energy = None
        self._gradient = None

    @property
    def kpt_comm(self):
        return self.ibzwfs.kpt_comm

    def set_scf_state(self, density, potential, hamiltonian, pot_calc):
        """
        Set the current SCF state used to evaluate the objective function
        """
        self.density = density
        self.potential = potential
        self.hamiltonian = hamiltonian
        self.pot_calc = pot_calc

    def _calc_obf_value_and_matrix_elements(self):
        """
        Calculate value of the objective function (energy)
        and hamiltonian matrix elements at self._a_vec_u

        Returns
        -------
        energy : float
            Value of the objective function.
        h_unn : ndarray
            Array of Hamiltonian matrix elements for each k-point or system.
            Shape = (nkps, ndim, ndim)
        """

        ibzwfs = self.ibzwfs
        a_vec_u = self.a_vec_u

        self.rotate_wfs(a_vec_u, ibzwfs, self.ref_orbitals)

        energy, self.dens_error = \
            self.update_density_and_potential(ibzwfs, self.density,
                                              self.pot_calc, self.potential,
                                              self.hamiltonian)

        self.error = 0.0
        h_unn = []

        for a, wfs in zip(a_vec_u, ibzwfs, strict=True):
            h_nn = self.matrix_calculator.calculate_matrix(wfs)
            wfs.domain_comm.broadcast(h_nn.data, 0)
            h_nn.tril2full()

            hc_mn, h_ij, h_ia =\
                self.get_ham_in_mol_orb_repr(h_nn.data, wfs,
                                             self._representation,
                                             self.use_egdecomp)

            self.error += wfs.weight * self.get_residual_error(
                wfs, hc_mn, h_ij)

            k = 2 / wfs.nspins
            f_n = k * wfs.myocc_n
            if self.use_egdecomp:
                h_ij = f_n * h_ij
                h_unn.append(h_ij)

            else:
                ind_up = a.ind_up
                if self._representation == 'u-invar':
                    h_ij = h_ia
                else:
                    if self._representation == 'full' and wfs.dtype == complex:
                        indl = np.tril_indices(h_ij.shape[0], -1)
                    else:
                        indl = np.tril_indices(h_ij.shape[0])
                    h_ij[indl] = np.inf
                    if self._representation == 'sparse':
                        h_ij = np.concatenate((h_ij, h_ia), axis=1)
                h_ij = h_ij.ravel()
                h_ij = h_ij[h_ij != np.inf]

                ones_mat = np.ones(shape=(len(f_n), len(f_n)))
                anti_occ = f_n * ones_mat - \
                    f_n[:, np.newaxis] * ones_mat
                anti_occ = anti_occ[ind_up]
                h_unn.append(anti_occ * h_ij)

        # Sum the residual over all k-points and spins
        self.error = self.kpt_comm.sum_scalar(float(self.error))

        self.tot_energy = energy

        return energy, h_unn

    def _gradient_from_matrix_elements(self, h_unn):
        if self.use_egdecomp:
            return super()._gradient_from_matrix_elements(h_unn)
        # In this case h_nn is already modified in
        # _calc_obf_value_and_matrix_elements
        return [h_nn * 2. for h_nn in h_unn]

    @property
    def tot_energy(self):
        """
        Current energy of the objective function

        Returns
        -------
        DFTEnergy
        """
        return self._tot_energy

    @tot_energy.setter
    def tot_energy(self, en):

        self._tot_energy = en

    def update_density_and_potential(self,
                                     ibzwfs,
                                     density,
                                     pot_calc,
                                     potential,
                                     hamiltonian):

        """
        Updates density and potential

        Returns:
            energies: DFTEnergy
        """

        density.update(ibzwfs, ked=pot_calc.xc.type == 'MGGA')
        dens_error = self.mixer.mix(density)
        potential, energies, _ = pot_calc.calculate(density,
                                                    ibzwfs,
                                                    potential.vHt_x)
        # Recalculate kinetic energy directly
        energies.set(kinetic=ibzwfs.calculate_kinetic_energy(
            hamiltonian, density), band=0.0)
        self.matrix_calculator = \
            hamiltonian.create_hamiltonian_matrix_calculator(potential)

        self.density = density
        self.potential = potential

        return energies, dens_error

    def rotate_wfs(self, a_vec_u, ibzwfs, ref_orbitals):
        """
        Apply unitary transformation U = exp(A) to
        the reference orbitals
        """
        for u, (a, wfs) in enumerate(zip(a_vec_u, ibzwfs)):

            # Make exponential matrix
            u_nn = a.rotation_mat

            self.apply_transformation(u_nn.T, wfs, ref_orbitals[u])

    def apply_transformation(self, u_mat, wfs, c_ref):

        dimens1 = u_mat.shape[1]
        dimens2 = u_mat.shape[0]

        wfs.C_nM.data[:dimens2] = u_mat @ c_ref.data[:dimens1]

        # update projections
        wfs._P_ani = None

    def get_ham_in_mol_orb_repr(self, h_mm, wfs, representation,
                                full_ham):

        """
        H = (C_nM @ H_MM @ C_nM.T.conj()).conj()
        for sparse and u_inv representation we calculate
        H_ij and H_ia, where i,j -- occupied and a - virtual
        H_ij is really needed only to calculate the residual later
        but it is not needed for u-invar representation.
        When matrix exp calculated using egdecomp method
        we need the whole matrix H though

        :return: H@C_nM[:occ].T, H_ij, H_ia or
                 H@C_nM.T, H, H_ia
        """

        c_nm = wfs.C_nM.data
        f_n = wfs.myocc_n > 1.0e-10
        occ = sum(f_n)

        if representation in ['sparse', 'u-invar'] \
                and not full_ham:
            hc_mn = h_mm.conj() @ c_nm[:occ].T
            h_ij = hc_mn.T.conj() @ c_nm[:occ].T
            h_ia = hc_mn.T.conj() @ c_nm[occ:].T
        else:
            hc_mn = h_mm.conj() @ c_nm.T
            h_ij = c_nm.conj() @ hc_mn
            h_ia = h_ij[:occ][:, occ:]

        return hc_mn, h_ij, h_ia

    def get_residual_error(self, wfs,
                           hc_mn, h_ij):
        """
        Calculate residual error of KS equations
        """

        c_nm = wfs.C_nM.data
        f_n = wfs.myocc_n * wfs.spin_degeneracy
        occ = sum(f_n > 1.0e-10)

        # calculate residual
        S_MM = wfs.S_MM.data
        hc_mn = hc_mn[:, :occ] - \
            S_MM.conj() @ c_nm[:occ].T @ h_ij[:occ, :occ]
        norm = sum(hc_mn.conj() * hc_mn * f_n[:occ])
        error = sum(norm.real)
        return error
