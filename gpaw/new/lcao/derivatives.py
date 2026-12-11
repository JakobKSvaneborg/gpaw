from copy import copy

import numpy as np

from gpaw.new.etdm.etdm import KArray
from gpaw.new.etdm.tools import random_a


class DerivativesNew:

    def __init__(self,
                 egsolver,
                 update_c_ref=True,
                 random_amat=False,
                 seed=None,
                 eps=1.0e-7):

        self.eps = eps

        self.a_vec = []
        self.ind_up = []
        for a in egsolver.objfunc.a_vec_u:
            rotation = copy(a)
            if random_amat:
                rotation.data = random_a(a.data.shape, a.dtype, seed)
            else:
                rotation.data = a.data.copy()
            self.a_vec.append(rotation)
            self.ind_up.append(rotation.ind_up)

        # reference orbitals
        self.c_ref = egsolver.ref_orbitals

        if update_c_ref:
            ibzwfs = egsolver.objfunc.ibzwfs
            egsolver.objfunc.rotate_wfs(self.a_vec, ibzwfs, self.c_ref)
            self.c_ref = [wfs.C_nM.copy() for wfs in ibzwfs]
            for a in self.a_vec:
                a.data = np.zeros_like(a.data)

    def get_analytical_derivatives(self,
                                   egsolver,
                                   what2calc='gradient'):

        """
        Calculate analytical gradient or approximation to the Hessian
        with respect to the elements of a skew-Hermitian matrix

        ONLY LCAO CASE

        egsolver: eigensolver
        """
        assert what2calc in ['gradient', 'hessian']

        if what2calc == 'gradient':
            objfunc = egsolver.objfunc
            use_egdecomp = objfunc.use_egdecomp
            objfunc.use_egdecomp = True
            try:
                analytical_der = calc_energy_and_gradient(
                    objfunc, self.a_vec, self.c_ref)[1]
            finally:
                objfunc.use_egdecomp = use_egdecomp
        else:
            # Calculate analytical approximation to hessian
            ibzwfs = egsolver.objfunc.ibzwfs
            analytical_der = np.hstack([egsolver.get_approx_analytical_hessian(
                wfs, wfs.dtype, ind_up)
                for wfs, ind_up in zip(ibzwfs, self.ind_up)])

            analytical_der = construct_real_hessian(analytical_der)
            analytical_der = np.diag(analytical_der)

        return analytical_der

    def get_numerical_derivatives(self, egsolver,
                                  what2calc='gradient'):

        """
        Get numerical derivatives (ONLY LCAO CASE)
        """

        # total dimensionality if matrices are real
        dim = sum([len(a.data) for a in self.a_vec])
        objfunc = egsolver.objfunc
        steps = [1.0, 1.0j] if objfunc.ibzwfs.dtype == complex else [1.0]
        use_energy_or_gradient = {'gradient': 0, 'hessian': 1}

        use_egdecomp = objfunc.use_egdecomp
        is_hessian = what2calc == 'hessian'
        a_vec = self.a_vec

        if what2calc == 'gradient':
            numerical_der = [np.zeros_like(a.data) for a in a_vec]
        else:
            numerical_der = np.zeros(shape=(len(steps) * dim,
                                            len(steps) * dim))
            # Use the full exponential even for the u-invar representation
            a_vec = [copy(a) for a in a_vec]
            for a in a_vec:
                a.force_egdecomp = True
                a.data = a.data.copy()

        row = 0
        f = use_energy_or_gradient[what2calc]

        for step in steps:
            for u, a in enumerate(a_vec):
                data = a.data
                for i, value in enumerate(data):
                    displaced = data.copy()
                    # The Hessian requires the exact orbital gradient
                    objfunc.use_egdecomp = use_egdecomp or is_hessian
                    try:
                        displaced[i] = value + step * self.eps
                        a.data = displaced
                        fplus = calc_energy_and_gradient(
                            objfunc, a_vec, self.c_ref)[f]

                        displaced[i] = value - step * self.eps
                        a.data = displaced
                        fminus = calc_energy_and_gradient(
                            objfunc, a_vec, self.c_ref)[f]
                    finally:
                        a.data = data
                        objfunc.use_egdecomp = use_egdecomp

                    derf = apply_central_finite_difference_approx(
                        fplus, fminus, self.eps, what2calc)

                    if what2calc == 'gradient':
                        numerical_der[u][i] += step * derf
                    else:
                        numerical_der[row] = construct_real_hessian(derf)

                    row += 1

        return numerical_der


def calc_energy_and_gradient(objfunc, a_vec, c_ref):
    """
    Evaluate the objective function for the rotations a_vec
    of the reference orbitals c_ref
    """
    a_vec_u, ref_orbitals = objfunc._a_vec_u, objfunc.ref_orbitals
    objfunc._a_vec_u, objfunc.ref_orbitals = a_vec, c_ref
    try:
        return objfunc._calc_energy_and_gradient()
    finally:
        objfunc._a_vec_u, objfunc.ref_orbitals = a_vec_u, ref_orbitals


def apply_central_finite_difference_approx(fplus, fminus, eps, what2calc):

    if what2calc == 'gradient':
        fplus = fplus.total_free
        fminus = fminus.total_free

    if isinstance(fplus, KArray) and isinstance(fminus, KArray):
        derf = np.hstack((fplus - fminus).a_ux) * 0.5 / eps
    elif isinstance(fplus, np.ndarray) and isinstance(fminus, np.ndarray):
        derf = (fplus - fminus) * 0.5 / eps
    elif isinstance(fplus, float) and isinstance(fminus, float):
        derf = (fplus - fminus) * 0.5 / eps
    else:
        raise ValueError()

    return derf


def construct_real_hessian(hess):

    if hess.dtype == complex:
        hess_real = np.hstack((np.real(hess), np.imag(hess)))
    else:
        hess_real = hess

    return hess_real
