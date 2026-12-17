from __future__ import annotations

from copy import deepcopy

from gpaw.occupations import ParallelLayout, create_occ_calc
from gpaw.old.band_descriptor import BandDescriptor
from gpaw.typing import Array2D


class OccupationNumberCalculator:
    def __init__(self,
                 dct,
                 pbc,
                 ibz,
                 nbands,
                 comms,
                 magmom_v,
                 ncomponents,
                 nelectrons,
                 rcell,
                 orbital_free: bool = False):
        if not dct:
            if not orbital_free:
                if pbc.any():
                    dct = {'name': 'fermi-dirac',
                           'width': 0.1}  # eV
                else:
                    dct = {'width': 0.0}
            else:
                dct = {'name': 'orbital-free'}

        if dct.get('fixmagmom'):
            if ncomponents == 1:
                dct = dct.copy()
                del dct['fixmagmom']
            assert ncomponents == 2

        kwargs = dct.copy()
        name = kwargs.pop('name', '')
        self._mom_parameters = deepcopy(dct) if name == 'mom' else None
        if name == 'mom':
            # Supply the requested occupations until wavefunctions are
            # available and the MOM calculator can be constructed.
            dct = {'name': 'fixed', 'numbers': deepcopy(kwargs['numbers'])}

        bd = BandDescriptor(nbands)  # dummy
        # Note that eigenvalues are not distributed over
        # the band communicator.
        self.occ = create_occ_calc(
            dct,
            parallel_layout=ParallelLayout(bd,
                                           comms['k'],
                                           comms['K']),
            nbands=nbands,
            nkpts=len(ibz),
            nelectrons=nelectrons,
            nspins=ncomponents % 3,
            fixed_magmom_value=magmom_v[2],
            rcell=rcell,
            monkhorst_pack_size=getattr(ibz.bz, 'size_c', None),
            bz2ibzmap=ibz.bz2ibz_K)
        self.name = 'mom' if name == 'mom' else self.occ.name
        self.extrapolate_factor = self.occ.extrapolate_factor

    def __str__(self):
        if self.name == 'mom' and getattr(self.occ, 'name', None) != 'mom':
            return 'Maximum overlap method'
        return str(self.occ)

    def initialize(self, dft):
        """Bind MOM to the wavefunctions of the assembled calculation."""
        if self._mom_parameters is None:
            return

        from gpaw.mom import OccupationsMOM
        from gpaw.new.backwards_compatibility import FakeWFS

        wfs = FakeWFS(dft.ibzwfs, dft.density, dft.potential, dft.setups,
                      dft.comm, self, dft.scf_loop.hamiltonian, dft.atoms,
                      scale_pw_coefs=True)
        kwargs = deepcopy(self._mom_parameters)
        del kwargs['name']
        self.occ = OccupationsMOM(wfs, **kwargs)
        self.extrapolate_factor = self.occ.extrapolate_factor
        wfs.occupations = self.occ

    def todict(self):
        parameters = deepcopy(self.occ.todict())
        if self.name == 'mom' and not self.occ.update_numbers:
            parameters['numbers'] = deepcopy(self._mom_parameters['numbers'])
        return parameters

    def _set_nbands(self, nbands):
        bd, kpt_comm, domain_comm = self.occ.parallel_layout
        self.occ = self.occ.copy(
            parallel_layout=ParallelLayout(BandDescriptor(nbands),
                                           kpt_comm, domain_comm))

    def calculate(self,
                  nelectrons: float,
                  eigenvalues: list[list[float]],
                  weights: list[float],
                  spins: list[int],
                  fermi_levels_guess: list[float] = None,
                  fix_fermi_level: bool = False
                  ) -> tuple[Array2D, list[float], float]:
        occs, fls, e = self.occ.calculate(nelectrons, eigenvalues, weights,
                                          spins,
                                          fermi_levels_guess, fix_fermi_level)
        return occs, fls, e

    def initialize_reference_orbitals(self):
        try:
            self.occ.initialize_reference_orbitals()
        except AttributeError:
            pass
