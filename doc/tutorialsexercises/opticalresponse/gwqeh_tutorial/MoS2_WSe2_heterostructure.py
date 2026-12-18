"""Example: G Delta-W correction for MoS2 in a MoS2/WSe2 heterostructure.

This script demonstrates how to compute band structure corrections for
a layer embedded in a heterostructure made of different materials. Each
material needs its own groundstate calculation and building block file.

Note: This example requires pre-calculated building blocks for both
MoS2 and WSe2. The WSe2 building block can be generated following the
same procedure as for MoS2 (Steps 1-2 in the tutorial).
"""
from gpaw import GPAW
from gpaw.response.gwqeh import GWQEHCorrection


def bands_around_gap(gpw, nval=2, ncond=2):
    """Band range with nval valence and ncond conduction bands.

    The number of occupied bands is obtained from the number of valence
    electrons in the (spin-paired) groundstate calculation.
    """
    calc = GPAW(gpw, txt=None)
    nocc = round(calc.get_number_of_electrons()) // 2
    return (nocc - nval, nocc + ncond)


# Define a MoS2/WSe2 bilayer heterostructure.
# The structure list contains the building block file for each layer,
# ordered from bottom to top.
structure = ['MoS2-bb.npz', 'WSe2-bb.npz']

# Interlayer distance between MoS2 and WSe2 (Angstrom).
# This is the distance between the metal atom planes of the two layers.
d = [6.5]

# Calculate the QP correction for the MoS2 layer (layer index 0).
# The 'calc' argument points to the MoS2 groundstate.
bands_mos2 = bands_around_gap('MoS2_fulldiag.gpw')
gwq_mos2 = GWQEHCorrection(calc='MoS2_fulldiag.gpw',
                           savefile='MoS2_in_hetero.npz',
                           kpts=[0],
                           bands=bands_mos2,
                           structure=structure,
                           d=d,
                           layer=0,
                           domega0=0.025,
                           omega2=10.0)

qp_mos2 = gwq_mos2.calculate_qp_correction()

print('MoS2 layer in MoS2/WSe2 heterostructure:')
for i, band in enumerate(range(*bands_mos2)):
    print(f'  Band {band}: {qp_mos2[0, 0, i]:.4f} eV')

# To compute the correction for the WSe2 layer, use layer=1
# and point 'calc' to the WSe2 groundstate. The band range must then be
# determined from the WSe2 groundstate as well:
#
# bands_wse2 = bands_around_gap('WSe2_fulldiag.gpw')
# gwq_wse2 = GWQEHCorrection(calc='WSe2_fulldiag.gpw',
#                            savefile='WSe2_in_hetero.npz',
#                            kpts=[0],
#                            bands=bands_wse2,
#                            structure=structure,
#                            d=d,
#                            layer=1,
#                            domega0=0.025,
#                            omega2=10.0)
# qp_wse2 = gwq_wse2.calculate_qp_correction()
