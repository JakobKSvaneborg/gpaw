.. _scissors operator:

==========================================
Scissors operator for LCAO and PW modes
==========================================

.. warning:: **Work in progress**

.. module:: gpaw.lcao.scissors
.. autofunction:: non_self_consistent_scissors_shift

In :ref:`lcao` we solve the following generalized eigenvalue problem:

.. math::

 \sum_\nu (H + \Delta H)_{\mu\nu} C_{\nu n}
 = \sum_{\nu} S_{\mu\nu} C_{\nu n} \epsilon_n,

where `\Delta H` is a scissors operator.

Space is divided into regions `\Omega_i` and for each region we define desired
shifts of the occupied and unoccupied bands: `\Delta^i_{\text{occ}}` and
`\Delta^i_{\text{unocc}}`.

For each region, we diagonalize the density-matrix

.. math::

  \rho_{\mu\nu} =
  \sum_n C_{\mu n} f_n C_{\nu n}^*

in the orbitals belonging to `\Omega_i`:

.. math::

   \sum_{\nu\in i}(S^{1/2}\rho S^{1/2})_{\mu\nu} V^i_{\nu\alpha} =
   \lambda^i_\alpha V^i_{\mu\alpha}.

Here, the eigenvalues `\lambda^i_\alpha` will be close to either zero or one and
the scissors operator is now given as:

.. math::

    \Delta H_{\mu\nu} = \sum_i \sum_{\mu'\in i,\nu'\in i} \sum_\alpha
    S^{1/2}_{\mu\mu'} V^i_{\mu'\alpha}
    (\lambda^i_\alpha \Delta^i_{\text{occ}} +
     (1 - \lambda^i_\alpha) \Delta^i_{\text{unocc}})
    V^{i*}_{\nu'\alpha} S^{1/2*}_{\nu'\nu}.


Plane waves with auxiliary atomic orbitals
==========================================

For a fixed geometry, use the same regions as in LCAO mode.  Each tuple
gives the occupied and unoccupied shifts in eV and the number of
consecutive atoms in the region.  For MoS2 as the first three atoms::

    calc = GPAW(mode={'name': 'pw', 'ecut': 340}, basis='dzp',
                eigensolver={'name': 'scissors',
                             'shifts': [(-0.5, 0.5, 3)]},
                kpts={'size': (6, 6, 1), 'gamma': True})

Here ``basis`` defines the auxiliary orbitals and the PW cutoff controls
the representation of the Kohn-Sham states.  Check convergence with
respect to both.  States outside the auxiliary subspace receive no
direct correction.  Even when one region covers all atoms, the correction
only acts within that subspace.

At each k-point let `\Phi` denote the auxiliary orbitals in plane waves
and `S_{\rm PAW}` the PAW overlap operator.  Form

.. math::

    B = S_{\rm PAW}\Phi(\Phi^\dagger S_{\rm PAW}\Phi)^{-1/2}.

The inverse square root is taken over all atoms, including any without
shifts.  For each spin, let `B_i` be the columns for region `i`.  At the
start of each SCF iteration compute `A_i=B_i^\dagger\Psi_{\rm occ}`.
The PW Hamiltonian applies the following operator to every trial vector:

.. math::

    \Delta H = \sum_i B_i \left[
        \Delta^i_{\rm unocc} I +
        (\Delta^i_{\rm occ}-\Delta^i_{\rm unocc}) A_i A_i^\dagger
        \right] B_i^\dagger .

The inner PW eigensolver uses PPCG.  With ``fixed_density()`` the
electrostatic and exchange-correlation potentials stay fixed while
the occupied subspace is updated at the new k-points.  Set
``convergence={'bands': ...}`` to include conduction bands of interest.

Use this experimental feature for spectra of insulating systems.
Both implementations round the sum of occupations per spin and k-point
to select the lowest occupied states.  The PW implementation supports
collinear semilocal calculations on CPU in double precision with
``parallel={'band': 1}``.  The projector cache stores one PW array per
auxiliary orbital and local k-point.  There is no consistent LAPS
total-energy functional implemented here.  Avoid total-energy comparisons,
forces, stress and full Hamiltonian diagonalization with this correction.

.. _scissors band structure:

WS2 layer on top of MoS2 layer
==============================

Band structures for:

* no shifts
  (``shifts=[]``)
* MoS2 gap opened up by 1.0 eV
  (``shifts=[(-0.5, 0.5, 3)]``)
* MoS2 shifted up by 0.5 eV and WS2 down by 0.5 eV
  (``shifts=[(0.5, 0.5, 3), (-0.5, -0.5, 3)]``)


.. figure:: mos2ws2.png

.. literalinclude:: mos2ws2.py

.. literalinclude:: plot_bs.py

.. tip::

   You can plot the JSON band-structure files with the command:
   ``ase band-structure <name>.json``.

To run the same three cases in both modes and save the band energies
and projection amplitudes, run the :download:`comparison script
<compare_scissors.py>` alongside ``mos2ws2.py`` in a fresh directory::

    python compare_scissors.py lcao
    python compare_scissors.py 340
