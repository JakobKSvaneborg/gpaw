"""Region-dependent self-consistent scissors in a PAW auxiliary basis."""
from __future__ import annotations

import numpy as np
from ase.units import Ha

from gpaw.core import PWArray, UGDesc
from gpaw.new.pw.hamiltonian import PWHamiltonian
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions


def dual_orbitals(wfs: PWFDWaveFunctions) -> PWArray:
    """Return B = S Phi (Phi† S Phi)^(-1/2), stored one orbital per row.

    S is the PAW overlap.  Orthogonalize *all* orbitals together before
    selecting regions, just as in the LCAO scissors operator.
    """
    assert isinstance(wfs.psit_nX, PWArray)
    pw = wfs.psit_nX.desc
    orbitals = pw.atom_centered_functions(
        [s.basis_functions_J for s in wfs.setups], wfs.relpos_ac,
        atomdist=wfs.atomdist)
    offsets = np.cumsum([0] + [s.nao for s in wfs.setups])
    m = int(offsets[-1])
    coefficients = orbitals.empty(m)
    for a, c_Mi in coefficients.items():
        c_Mi[:] = 0.0
        np.fill_diagonal(c_Mi[offsets[a]:offsets[a + 1]], 1.0)
    phi = pw.zeros(m)
    orbitals.add_to(phi, coefficients)

    # S Phi = Phi + p DeltaS <p|Phi>
    sphi = phi.copy()
    p = wfs.pt_aiX.integrate(phi)
    ds = wfs.setups.get_overlap_corrections(p.layout.atomdist, np)
    dp = p.new()
    p.block_diag_multiply(ds, out_ani=dp)
    wfs.pt_aiX.add_to(sphi, dp)
    gram = sphi.integrate(phi).T
    e, u = np.linalg.eigh(gram)
    if e[0] <= 1e-10 * e[-1]:
        raise ValueError('Linearly dependent scissors basis. Increase the '
                         'PW cutoff or use fewer auxiliary orbitals.')
    lowdin = (u / np.sqrt(e)) @ u.T.conj()
    phi.data[:] = lowdin.T @ sphi.data
    return phi


class ScissorsPWHamiltonian(PWHamiltonian):
    """Apply B D B† to trial states, with D fixed during each inner solve."""

    def __init__(self, grid: UGDesc, dtype, shifts, setups, symmetries):
        from gpaw.lcao.scissors import check_symmetries

        super().__init__(grid, dtype)
        offsets = np.cumsum([0] + [s.nao for s in setups])
        self.regions = []
        first = 0
        for v, c, count in shifts:
            if count <= 0 or first + count > len(setups):
                raise ValueError('Invalid atom count in scissors region')
            stop = first + count
            indices = np.arange(offsets[first], offsets[stop])
            self.regions.append((indices, v / Ha, c / Ha))
            first = stop
        check_symmetries(symmetries, shifts)
        self.duals: dict[tuple, PWArray] = {}
        self.blocks: dict[tuple, np.ndarray] = {}

    def move(self, relpos_av):
        self.duals.clear()
        self.blocks.clear()

    def update_wave_functions(self, ibzwfs, forces=False):
        if forces:
            raise NotImplementedError('PW scissors forces are unavailable')
        self.blocks.clear()
        for wfs in ibzwfs:
            if not wfs.has_occs:
                continue
            k = tuple(wfs.kpt_c)
            if k not in self.duals:
                self.duals[k] = dual_orbitals(wfs)
            b = self.duals[k]
            # Mirror the integer-occupied subspace used in LCAO mode.
            nocc = int(round(wfs.occ_n.sum()))
            # PWArray.integrate conjugates its *second* argument.
            a_Mn = b.integrate(wfs.psit_nX[:nocc]).conj()
            d_MM = np.zeros((len(a_Mn), len(a_Mn)), dtype=a_Mn.dtype)
            for i, v, c in self.regions:
                a = a_Mn[i]
                d_MM[np.ix_(i, i)] = (v - c) * (a @ a.T.conj())
                d_MM[i, i] += c
            self.blocks[k, wfs.spin] = d_MM

    def apply_orbital_dependent(self, ibzwfs, D_asii, psit_nG, spin,
                                out=None, calculate_energy=False, F_av=None):
        k = tuple(psit_nG.desc.kpt_c)
        d_MM = self.blocks.get((k, spin))
        if d_MM is not None:
            b = self.duals[k]
            a_Mn = b.integrate(psit_nG).conj()
            out.data[:] += (d_MM @ a_Mn).T @ b.data
