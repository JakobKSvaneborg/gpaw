from gpaw.mpi import world
from gpaw.response.df import DielectricFunction
from gpaw.response.qeh import QEHChiCalc

from qeh.bb_calculator.chicalc import ChiHandler
from qeh.bb_calculator.bb_builder import interpolate_chi_to_bb

# Set up dielectric function calculator
df = DielectricFunction(calc='MoS2_fulldiag.gpw',
                        frequencies={'type': 'nonlinear',
                                     'omegamax': 15,
                                     'domega0': 0.05,
                                     'omega2': 5.0},
                        ecut=50,
                        rate=0.01,
                        truncation='2D')

# Calculate chi and construct the building block with a monopole and
# a dipole basis function (aN=2)
chicalc = QEHChiCalc(df)
chihandler = ChiHandler('MoS2', chicalc, q_max=1.5)
chihandler.calculate_chi_2d()

if world.rank == 0:
    interpolate_chi_to_bb('MoS2', aN=2)

print('Building block saved to MoS2-bb.npz')
