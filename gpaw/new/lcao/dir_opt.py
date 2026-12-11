from copy import copy

import numpy as np
import warnings
from gpaw import BadParallelization
from gpaw.mixer.base import BaseMixer
from gpaw.new.energies import DFTEnergies
from gpaw.new.ibzwfs import IBZWaveFunctions
from gpaw.new.density import Density
from gpaw.new.hamiltonian import Hamiltonian
from gpaw.new.potential import Potential
from gpaw.new.lcao.eigensolver import LCAOEigensolver
from gpaw.new.etdm.etdm import ETDM, KArray
from gpaw.new.etdm.objfunc_lcao import LCAOObjectiveFunction
from gpaw.new.etdm.tools import sort_orbitals_according_to_occ, \
    sort_orbitals_according_to_energies


class DirOptLCAO(LCAOEigensolver):
    updates_density_and_potential = True

    def __init__(self,
                 basis,
                 occ_calc,
                 mixer,
                 representation='sparse',
                 update_ref_orbitals_counter=20,
                 matrix_exp='pade-approx',
                 searchdir_algo=None,
                 linesearch_algo={'name': 'max-step',
                                  'max_step': 0.25},
                 excited_state=False
                 ):
        """Class for direct orbital optimization in LCAO mode
        Args:
            basis : basis set
            occ_calc : occupation number calculator
            representation: str
                How to store the elements of the anti-Hermitian matrix for the
                matrix exponential. Can be one of 'sparse' (default), 'full',
                'u-invar'. The latter can be used only for unitary invariant
                functionals, such as Kohn-Sham functionals when the occupied
                orbitals have the same occupation number, but not for orbital
                density dependent functionals, such as when using PZ-SIC.
                Defaults to 'sparse'.
            matrix_exp: str
                Algorithm for calculating the matrix exponential and the
                gradient with respect to the elements of the anti-Hermitian
                matrix for the exponential transformation.
                Can be one of 'pade-approx' or 'egdecomp'
                Defaults to 'pade-approx'.
            searchdir_algo: str or dict
                Search direction algorithm. Can be one of the algorithms
                available in searchdir.py:
                'l-bfgs': Limited-memory BFGS
                'l-bfgs-p': Limited-memory BFGS with preconditioner presented
                    in :doi:`10.1016/j.cpc.2021.108047`
                'LSR1': limited-memory SR1 algorithm presented in
                    :doi:`10.1021/acs.jctc.0c00597`
                Defaults to 'l-bfgs-p'.
            linesearch_algo: dict
                Line search algorithm, only max step is implemented.
                'max-step': The quasi-Newton step is scaled if it exceeds a
                    maximum step length.
                    The default maximum step length is 0.25, and can be changed
                    by supplying a dictionary:
                    {'name': 'max-step', 'max_step': max_step}, where max_step
                    should be a float
                Defaults to {'name': 'max-step', 'max_step': 0.25}.
        """
        if representation not in ['sparse', 'u-invar', 'full']:
            raise ValueError(f'Unknown representation: {representation}')
        if matrix_exp not in ['egdecomp', 'egdecomp-u-invar', 'pade-approx']:
            raise ValueError(f'Unknown matrix_exp: {matrix_exp}')
        if matrix_exp == 'egdecomp-u-invar' and representation != 'u-invar':
            raise ValueError('Use u-invar representation with '
                             'egdecomp-u-invar')

        self.name = 'etdm-lcao'
        self.representation = representation
        self.matrix_exp = matrix_exp
        self.update_ref_orbitals_counter = update_ref_orbitals_counter
        self.searchdir_algo = searchdir_algo

        # determine search direction algorithm
        if isinstance(searchdir_algo, dict):
            self.searchdir_algo_name = searchdir_algo['name']
        elif searchdir_algo is None and excited_state is False:
            self.searchdir_algo_name = 'l-bfgs-p'
        elif searchdir_algo is None and excited_state is True:
            self.searchdir_algo_name = 'LSR1P'
        else:
            self.searchdir_algo_name = searchdir_algo

        self.occ_calc = occ_calc
        # Density mixing would make energy and gradient inconsistent
        if type(mixer) is not BaseMixer:
            raise ValueError(
                "Please use: mixer={'backend': 'no-mixing'}")
        self.mixer = mixer
        self.log = None
        self.linesearch_algo = linesearch_algo
        self.iter = 0
        self.excited_state = excited_state
        self.ortho = 'gramschmidt'
        # Generate initial orbitals only for ground-state calculations
        self.need_init_orbs = True

        if self.excited_state:
            self.need_init_orbs = False

        super().__init__(basis)

        # MISSING: get functional, randomize orbitals
        # MISSING: localize for sic

    def initialize(self, ibzwfs, density, potential, hamiltonian, pot_calc):
        """
        Initialization. One iteration of eigensolver, calculation of
        occupation numbers, reordering of orbitals and creation of
        objective function and etdm classes.
        Set first reference orbitals and keyword for preconditioner
        """

        # Direct optimization works with all bands on each rank
        if ibzwfs.band_comm.size > 1:
            raise BadParallelization(
                'Band parallelization is not supported')
        # The orbitals are rotated among all bands
        if ibzwfs.nbands != self.basis.Mmax:
            raise ValueError("Please use: nbands='nao'")
        # The energy functional is valid only for fixed occupation numbers
        if getattr(self.occ_calc.occ, 'name', None) not in ['fixed-uniform',
                                                            'mom']:
            raise ValueError(
                "Please use: occupations={'name': 'fixed-uniform'}")

        # Generate initial orbitals only when none are available
        # Reuse and orthonormalize existing orbitals, also after atomic moves
        need_canon_coef = (self.need_init_orbs and
                           not ibzwfs.has_wave_functions())
        if need_canon_coef:
            super().iterate(ibzwfs, density, potential, hamiltonian)
        else:
            for wfs in ibzwfs:
                wfs.orthonormalize(type=self.ortho)
        self.need_init_orbs = False

        if any(not wfs.has_eigs for wfs in ibzwfs):
            # Moving atoms removes eigenvalues. Evaluate orbital energies
            # for reused orbitals
            matrix_calculator = \
                hamiltonian.create_hamiltonian_matrix_calculator(potential)
            for wfs in ibzwfs:
                if not wfs.has_eigs:
                    h_mm = matrix_calculator.calculate_matrix(wfs)
                    wfs.domain_comm.broadcast(h_mm.data, 0)
                    c_nm = wfs.C_nM.data
                    wfs.eig_n = np.einsum('nM,nM->n', c_nm @ h_mm.data.conj(),
                                          c_nm.conj()).real

        nelectrons = density.nvalence - density.charge + pot_calc.charge
        ibzwfs.calculate_occs(self.occ_calc, nelectrons)

        self.initial_sort_orbitals(ibzwfs, self.occ_calc)
        self.initialize_mom_reference_orbitals(ibzwfs, nelectrons)

        # Set reference orbitals
        self.ref_orbitals = []
        for wfs in ibzwfs:
            self.ref_orbitals.append(wfs.C_nM.copy())

        # Initialize objective function
        self.objfunc = LCAOObjectiveFunction(ibzwfs, self.ref_orbitals,
                                             self.representation,
                                             self.matrix_exp, self.mixer)
        self.objfunc.set_scf_state(density, potential, hamiltonian, pot_calc)

        for wfs in ibzwfs:
            f_unique = np.unique(wfs.myocc_n)
            if len(f_unique) > 2 and self.representation == 'u-invar':
                warnings.warn("Use representation == 'sparse' when "
                              "there are unequally occupied orbitals "
                              "as the functional is not unitary invariant")

        # Set a_u_init and indices
        a = []
        self.ind_up = []
        shape = []
        for u in range(len(self.objfunc.a_vec_u)):
            shape.append(len(self.objfunc.a_vec_u[u].data))
            a.append(self.objfunc.a_vec_u[u].data)
            self.ind_up.append(self.objfunc.a_vec_u[u].ind_up)

        self.ind_up = KArray(self.ind_up, comm=self.objfunc.kpt_comm)
        a_u_init = KArray(a, comm=self.objfunc.kpt_comm)

        # Initialize ETDM
        self.etdm = ETDM(self.objfunc, a_u_init,
                         mode='lcao',
                         update_ref=False,
                         searchdir_algo=(self.searchdir_algo or
                                         self.searchdir_algo_name),
                         linesearch_algo=self.linesearch_algo)

        self.precond = False
        self.iter += 1

    def iterate(self,
                ibzwfs: IBZWaveFunctions,
                density: Density,
                potential: Potential,
                hamiltonian: Hamiltonian,
                pot_calc=None,
                energies=None) -> tuple[float, float, DFTEnergies]:
        """
        One iteration of direct optimization for LCAO
        """

        # Initialization
        if self.iter == 0:
            self.initialize(ibzwfs, density, potential, hamiltonian, pot_calc)

        # Evaluate the objective function with the current SCF state
        self.objfunc.set_scf_state(density, potential, hamiltonian, pot_calc)

        self.update_ref_orbitals(ibzwfs)

        # Preconditioning
        if not self.precond or self.searchdir_algo_name == 'l-bfgs-p':
            self.prec = self.get_preconditioner(ibzwfs, self.ind_up)
            self.precond = True

        # One step of etdm
        self.etdm.one_iteration(precond=self.prec)

        # Calculate the energy and gradient for the next iteration
        # (cached by etdm until the parameters change)
        self.etdm.gradient

        self.iter += 1

        # error on the density
        self.dens_error = self.objfunc.dens_error
        self.density = self.objfunc.density
        self.potential = self.objfunc.potential

        if getattr(self.occ_calc.occ, 'name', None) == 'mom':
            occupations = [wfs.occ_n.copy() for wfs in ibzwfs]
            nelectrons = density.nvalence - density.charge + pot_calc.charge
            ibzwfs.calculate_occs(self.occ_calc, nelectrons)
            self.check_mom(ibzwfs, occupations, hamiltonian, pot_calc)

        self.objfunc.tot_energy.sanity_check()
        return 0.0, self.objfunc.error, self.objfunc.tot_energy

    def calculate_occs(self, ibzwfs, occ_calc, nelectrons,
                       fix_fermi_level=False):
        if getattr(occ_calc.occ, 'name', None) == 'mom':
            # occupation numbers evaluated inside the direct optimizer
            return 0.0, 0.0, 0.0
        return super().calculate_occs(ibzwfs, occ_calc, nelectrons,
                                      fix_fermi_level)

    def update_to_canonical_orbitals(self, wfs, hamiltonian,
                                     potential,
                                     update_orb_to_canonical=False):
        """
        Update to canonical orbitals at the end of the scf cycle
        """

        matrix_calculator = \
            hamiltonian.create_hamiltonian_matrix_calculator(potential)
        h_mm = matrix_calculator.calculate_matrix(wfs)
        wfs.domain_comm.broadcast(h_mm.data, 0)

        if update_orb_to_canonical:
            # Diagonalize entire Hamiltonian matrix
            coefficients, wfs.eig_n = \
                self.rotate_subspace(h_mm.data, wfs.C_nM.data)
            wfs.C_nM.data[:] = coefficients
        else:
            # Diagonalize equally occupied subspaces separately
            occ_n = wfs.myocc_n
            f_unique = np.unique(occ_n)
            for f in f_unique:
                wfs.C_nM.data[occ_n == f, :], wfs.eig_n[occ_n == f] = \
                    self.rotate_subspace(h_mm.data,
                                         wfs.C_nM.data[occ_n == f, :])

        # missing sic option

        # update projections
        wfs._P_ani = None

    def rotate_subspace(self, h_mm, c_nm):
        """
        Choose canonical orbitals
        """
        l_nn = c_nm @ h_mm.conj() @ c_nm.conj().T
        eps, w = np.linalg.eigh(l_nn)
        return w.T.conj() @ c_nm, eps

    def update_ref_orbitals(self, ibzwfs, *, force=False):
        """
        Update reference orbitals and reset search direction algorithm
        """
        counter = self.update_ref_orbitals_counter

        if force or (self.iter % counter == 0 and self.iter > 1):
            # set reference orbitals
            for u, wfs in enumerate(ibzwfs):
                n_dim = self.objfunc._a_vec_u[u]._ndim
                self.ref_orbitals[u].data = np.copy(wfs.C_nM.data[:n_dim])

            self.etdm.a_u = 0.0 * self.etdm.a_u
            self.objfunc.a_vec_u = self.etdm.a_u.a_ux

            self.iter = 1
            self.etdm.searchdir_algo.reset()
            self.precond = False

    def check_mom(self, ibzwfs, occupations, hamiltonian, pot_calc):
        """Restart if MOM changes occupation.
        """
        mom = self.occ_calc.occ
        changed = any(not np.array_equal(wfs.occ_n, occ_n)
                      for wfs, occ_n in zip(ibzwfs, occupations))
        reordered = sort_orbitals_according_to_occ(ibzwfs, mom=mom)
        changed = bool(ibzwfs.kpt_comm.max_scalar(int(changed)))
        if not (changed or reordered):
            return None

        if self.log is not None:
            self.log('MOM has detected variational collapse, '
                     'occupied orbitals have changed')

        # Canonicalize the full space and select the target occupied
        # subspaces again
        for wfs in ibzwfs:
            self.update_to_canonical_orbitals(
                wfs, hamiltonian, self.potential, update_orb_to_canonical=True)
        nelectrons = (self.density.nvalence - self.density.charge +
                      pot_calc.charge)
        ibzwfs.calculate_occs(self.occ_calc, nelectrons)
        sort_orbitals_according_to_occ(ibzwfs, mom=mom)
        self.update_ref_orbitals(ibzwfs, force=True)

        # Calculate the energy and gradient with the new reference orbitals
        self.etdm.gradient
        self.dens_error = self.objfunc.dens_error
        self.density = self.objfunc.density
        self.potential = self.objfunc.potential
        return self.objfunc.error, self.objfunc.tot_energy

    def check_mom_no_update_of_occupations(self, ibzwfs):
        """Warn about variational collapse after getting canonical
           orbitals without updating occupation numbers"""
        mom = copy(self.occ_calc.occ)
        mom.numbers = mom.numbers.copy()
        f_sn = mom.update_occupations()
        changed = any(not np.array_equal(wfs.occ_n, f_sn[wfs.spin])
                      for wfs in ibzwfs)
        if ibzwfs.kpt_comm.max_scalar(int(changed)):
            warnings.warn('MOM has detected variational collapse '
                          'after getting canonical orbitals. Check '
                          'that the orbitals are consistent with the '
                          'initial guess.')

    def postprocess(self, ibzwfs, density, potential, hamiltonian,
                    maxiter, cc, log):

        for wfs in ibzwfs:
            self.update_to_canonical_orbitals(wfs,
                                              hamiltonian,
                                              potential)

        occ = self.occ_calc.occ
        mom = occ if getattr(occ, 'name', None) == 'mom' else None
        if mom is not None:
            self.check_mom_no_update_of_occupations(ibzwfs)

        if self.excited_state:
            # reorder orbitals according to energies
            sort_orbitals_according_to_energies(hamiltonian, ibzwfs, mom=mom)
            if mom is not None:
                if not mom.update_numbers:
                    for wfs, occ_n in zip(ibzwfs,
                                          self.initial_occupation_numbers):
                        mom.numbers[wfs.spin] = occ_n
            else:
                for i, wfs in enumerate(ibzwfs):
                    wfs._occ_n = self.initial_occupation_numbers[i]

        # Reset the counter, so that the next SCF run initializes again
        self.iter = 0

    def get_preconditioner(self, ibzwfs, ind_up):
        """
        Get the preconditioner for the search algorithm:
        approximate analytical hessian and then apply correction
        """
        if self.searchdir_algo_name == 'l-bfgs-p':
            beta0 = self.etdm.searchdir_algo.beta0
            gamma = 0.25
        else:
            beta0 = 1.0
            gamma = 0.0

        if not self.precond:
            self.hess = [self.get_approx_analytical_hessian(
                wfs, ibzwfs.dtype, ind_up.a_ux[i])
                for i, wfs in enumerate(ibzwfs)]
        prec = []

        for i, wfs in enumerate(ibzwfs):
            w = ((2.0 / wfs.nspins) * wfs.weight) / (3.0 - wfs.nspins)
            hess = self.hess[i]

            precond = np.zeros_like(hess)

            correction = w * gamma * beta0 ** (-1)
            if self.searchdir_algo_name != 'l-bfgs-p':
                correction = np.zeros_like(hess)
                zeros = abs(hess) < 1.0e-4
                correction[zeros] = 1.0
            precond += 1. / ((1 - gamma) * hess.real + correction)
            if ibzwfs.dtype == complex:
                precond += 1.j / ((1 - gamma) * hess.imag + correction)

            prec.append(precond)

        return KArray(prec, comm=self.objfunc.kpt_comm)

    def get_approx_analytical_hessian(self, wfs, dtype, ind_up):
        """
        Calculate the following diagonal approximation to the Hessian:
        h_{lm, lm} = -2.0 * (eps_n[l] - eps_n[m]) * (f[l] - f[m])
        """
        k = 2 / wfs.nspins * wfs.weight
        f_n = k * wfs.myocc_n
        eps_n = wfs.myeig_n

        if ind_up:
            il1 = list(ind_up)
        else:
            il1 = list(np.tril_indices(eps_n.shape[0]))

        hess = np.zeros(len(il1[0]), dtype=dtype)
        x = 0
        for n, m in zip(*il1):
            df = f_n[n] - f_n[m]
            hess[x] = -2.0 * (eps_n[n] - eps_n[m]) * df
            if abs(hess[x]) < 1.0e-10:
                hess[x] = 0.0
            if dtype == complex:
                hess[x] += 1.0j * hess[x]
            x += 1

        return hess

    def initial_sort_orbitals(self, ibzwfs, occ_calc):
        """Sort orbitals and MOM numbers to remove occupation holes"""
        self.initial_occupation_numbers = [wfs.occ_n.copy() for wfs in ibzwfs]
        occ = occ_calc.occ
        mom = occ if getattr(occ, 'name', None) == 'mom' else None
        sort_orbitals_according_to_occ(ibzwfs, mom=mom)

    def initialize_mom_reference_orbitals(self, ibzwfs, nelectrons):
        """Initialize MOM references after orthonormalization and sorting."""
        occ = self.occ_calc.occ
        if getattr(occ, 'name', None) == 'mom':
            occ.initialize_reference_orbitals()
            ibzwfs.calculate_occs(self.occ_calc, nelectrons)
