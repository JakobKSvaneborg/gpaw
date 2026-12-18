from gpaw import GPAW
from gpaw.response.gwqeh import GWQEHCorrection

# Determine the band range from the number of valence electrons in the
# groundstate: for a spin-paired calculation, bands 0 ... nocc - 1 are
# occupied. We include 2 valence + 2 conduction bands around the gap.
calc = GPAW('MoS2_fulldiag.gpw', txt=None)
nocc = round(calc.get_number_of_electrons()) // 2
bands = (nocc - 2, nocc + 2)

# Define heterostructure: bilayer MoS2/MoS2
# Each entry in 'structure' is a dielectric building block file.
# 'd' contains the interlayer distances (one fewer than layers).
structure = ['MoS2-bb.npz', 'MoS2-bb.npz']
d = [6.15]  # Interlayer distance in Angstrom

# Set up G Delta-W QEH calculation
gwq = GWQEHCorrection(calc='MoS2_fulldiag.gpw',
                      savefile='MoS2_gwqeh_out.npz',
                      kpts=[0],           # Gamma point (correction is ~k-independent)
                      bands=bands,        # 2 valence + 2 conduction bands
                      structure=structure,
                      d=d,
                      layer=0,            # Compute correction for first layer
                      domega0=0.025,      # Frequency grid: min spacing (eV)
                      omega2=10.0)        # Frequency grid: doubling energy (eV)

# Calculate quasiparticle correction (runs self-energy calculation internally)
qp_correction = gwq.calculate_qp_correction()

print('G Delta-W QP corrections (eV):')
for i, band in enumerate(range(*bands)):
    print(f'  Band {band}: {qp_correction[0, 0, i]:.4f} eV')
