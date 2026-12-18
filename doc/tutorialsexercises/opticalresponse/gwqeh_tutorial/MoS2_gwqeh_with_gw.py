"""Combine monolayer GW with G Delta-W QEH heterostructure correction.

This gives the most accurate quasiparticle energies: the monolayer GW
calculation provides the self-energy and renormalization factor Z for
the isolated layer, while the G Delta-W QEH correction accounts for
the additional screening from neighboring layers.

The final QP energies are:
    E_QP^HS = E_QP^mono + Z * Delta Sigma
"""
from gpaw import GPAW
from gpaw.response.g0w0 import G0W0
from gpaw.response.gwqeh import GWQEHCorrection

# Band range: 2 valence + 2 conduction bands around the gap, determined
# from the number of valence electrons (spin-paired: nocc occupied bands).
# The same range must be used for the GW and the G Delta-W calculations.
calc = GPAW('MoS2_fulldiag.gpw', txt=None)
nocc = round(calc.get_number_of_electrons()) // 2
bands = (nocc - 2, nocc + 2)

# Step A: Run standard G0W0 calculation for isolated MoS2 monolayer.
# This provides the monolayer QP energies and the Z factor.
gw = G0W0(calc='MoS2_fulldiag.gpw',
          bands=bands,
          ecut=80,
          truncation='2D',
          nblocksmax=True,
          q0_correction=True,
          filename='MoS2_gw')

gw.calculate()

# Step B: Run G Delta-W QEH calculation using GW results.
# The gwfile provides Z from the monolayer GW calculation.
structure = ['MoS2-bb.npz', 'MoS2-bb.npz']
d = [6.15]

gwq = GWQEHCorrection(calc='MoS2_fulldiag.gpw',
                      gwfile='MoS2_gw_results_GW.pckl',
                      savefile='MoS2_gwqeh_full.npz',
                      kpts=[0],
                      bands=bands,
                      structure=structure,
                      d=d,
                      layer=0,
                      domega0=0.025,
                      omega2=10.0)

# Get full QP energies: E_QP^mono + Delta E_QP
qp_energies = gwq.calculate_qp_energies()

print('Full quasiparticle energies (monolayer GW + heterostructure correction):')
for i, band in enumerate(range(*bands)):
    print(f'  Band {band}: {qp_energies[0, 0, i]:.4f} eV')
