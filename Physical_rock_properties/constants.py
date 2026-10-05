"""Rock-property statistics and generalized lithofacies class constants."""

# Rock property constants and class generalization constants

# Code 0 is reserved for default/no-data. The property vectors below follow the
# exact numeric order of the 10-class mapping.

lf10_to_number = {'default' : 0, 'felint' : 1, 'intint': 2, 'mafint' : 3, 'felvol' : 4, 'intvol' : 5, 'mafvol' : 6, 'ulmaf' : 7,
                  'sedM': 8, 'sedB': 9}

# Densities are in g/cm^3; contrasts calculated in functions.
lf10_means_den = [2.74, 2.74, 2.80, 2.90, 2.78, 2.71, 2.84, 2.87, 2.77, 2.73]
lf10_sigmas_den = [0.1066, 0.1066, 0.1731, 0.2968, 0.1464, 0.2279, 0.275, 0.0779, 0.2326, 0.0989]

# define mag susc in (10^{-3}) SI units - conversion to SI is done in the code
lf10_means_sus = [4.08, 4.08, 8.12, 16.62, 2.92, 3.785, 10.71, 23.00, 18.00, 2.435]
lf10_sigmas_sus = [4.65, 4.65, 8.207, 15.77, 4.548, 4.06, 10.20, 16.75, 12.07, 1.5]

# from log_10(susc in (10^{-3}) SI units) -conversion to SI done in the code
lf10_log_means_sus =   [-0.05, -0.05, 0.077, 0.36, -0.172, 0.03194, 0.1955, 0.613, 0.4324, -0.14]
lf10_log_sigmas_sus =   [0.65, 0.65, 0.55, 0.759, 0.545, 0.5369, 0.6011, 0.607, 0.618, 0.5336]
