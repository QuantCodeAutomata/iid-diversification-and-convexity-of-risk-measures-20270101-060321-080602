"""Experiment parameters for the numerical verification of Ren and Wang (2027).

The paper is theoretical: unless a section is cited, a value is a computational
choice that the paper does not specify.
"""

# --- Common: execution ----------------------------------------------------
N_WORKERS = 4  # worker processes of the Monte Carlo suite

# --- Common: Monte Carlo --------------------------------------------------
# Monte Carlo draws of each iid copy per configuration; not specified in the paper.
N_SAMPLES = 200_000
# Contiguous batches used for the standard error of a difference; not specified in the paper.
N_BATCHES = 20
# Independent random seeds of every Monte Carlo check; not specified in the paper.
SEEDS = (11, 23, 37)
# A Monte Carlo comparison is a violation if diff > Z_TOL * standard error; not specified.
Z_TOL = 4.0
# Absolute tolerance of a comparison, in loss units (floating-point noise); not specified.
ABS_TOL = 1e-9
# Tolerance on partial sums in the majorization order (Section 2.1); not specified.
MAJORIZATION_TOL = 1e-12
# Absolute x tolerance of the shortfall root and the OCE minimiser; not specified.
SOLVER_XTOL = 1e-12
# Grid points bracketing the OCE infimum before bounded refinement; not specified.
OCE_GRID_POINTS = 21
# Largest gap between atoms of an exact weighted sum that are merged, loss units; not specified.
ATOM_TOL = 1e-11

# Gauss-Legendre nodes per linear piece of a survival function; not specified.
QUADRATURE_NODES = 64

# --- Common: test distributions of the loss X (bounded, not specified in the paper)
TWO_POINT_VALUES = (-1.0, 2.0)  # atoms, loss units
TWO_POINT_PROBS = (0.7, 0.3)  # probabilities of the atoms
BERNOULLI_P = 0.3  # success probability
UNIFORM_BOUNDS = (-1.0, 1.0)  # support end points, loss units
TRUNC_NORMAL_MEAN_STD = (0.0, 1.0)  # location and scale before truncation
TRUNC_NORMAL_BOUNDS = (-2.0, 2.0)  # truncation end points, loss units
MIXTURE_WEIGHTS = (0.5, 0.3, 0.2)  # weights of the two uniforms and the atom
MIXTURE_UNIFORMS = ((-2.0, -1.0), (0.0, 1.0))  # supports of the uniform components
MIXTURE_ATOM = 2.0  # location of the atom, loss units
# Finite-support laws evaluated exactly: name -> (atoms, probabilities).
EXACT_LAW_ATOMS = (
    ("bernoulli", (0.0, 1.0), (0.7, 0.3)),
    ("two_point", (-3.0, 1.0), (0.2, 0.8)),
    ("three_point", (-2.0, 0.0, 3.0), (0.3, 0.5, 0.2)),
    ("skewed", (0.0, 1.0, 5.0), (0.6, 0.3, 0.1)),
)

# --- Common: weight configurations ---------------------------------------
DIMENSIONS = (2, 3, 4, 5)  # pool sizes n of the weight vectors
N_MAJORIZED_PAIRS = 8  # random pairs u < v per pool size
N_RANDOM_WEIGHTS = 5  # random simplex weights per pool size (IDC)
DIRICHLET_ALPHA = 1.0  # Dirichlet concentration of random weights
N_ROBIN_HOOD_TRANSFERS = 2  # transfers applied to v to obtain u
POOL_MAX_N = 5  # IPM compares n + 1 with n for n = 1..POOL_MAX_N, IPC uses n = 2..POOL_MAX_N

# --- Common: generators --------------------------------------------------
CVAR_ALPHA = 0.9  # level of the CVaR distortion min(p / (1 - alpha), 1)
EXPECTILE_SLOPES = (2.0, 0.5)  # slopes of the convex loss on the positive/negative side

# --- Experiment 1: implication hierarchy (Proposition 2.2) ----------------
EXP1_N_DEPENDENT_PAIRS = 40  # random dependent pairs (X, Y) for the CX/QC checks
EXP1_MIXING_WEIGHTS = (0.25, 0.5, 0.75)  # lambda of the convexity inequality
EXP1_DEPENDENT_ATOMS = 6  # states of the finite probability space of (X, Y)
EXP1_SPREADS = (0.25, 1.0)  # size d of the mean-preserving spread X + (+-d), loss units

# --- Experiment 2: expected-loss functionals (Proposition 3.1) ------------
EXP2_GRID_BOUNDS = (-5.0, 5.0)  # range of x and y in the IPC-violation search
EXP2_GRID_POINTS = 201  # grid points per axis

# --- Experiment 3: shortfall risk measures (Section 3.2) ------------------
EXP3_WIDE_INSTANCES = 3000  # random wide-range laws of the IDC/IPM check of Example 3.4
EXP3_DIMENSIONS = (2, 3, 4, 5, 6)  # pool sizes of the IDC check
EXP3_POOL_MAX_N = 6  # IPM compares n + 1 with n for n = 1..6
EXP3_PROOF_X = (-8.0, -6.0, -5.0, -4.0, -1.0, 1.0)  # x of the Theorem 3.2 construction
EXP3_PROOF_T = (0.5, 1.0, 2.0, 3.0)  # t of the Theorem 3.2 construction
EXP3_PROOF_D_MARGINS = (0.5, 2.0, 4.0)  # d = max(|x|, t) + margin
EXP3_RANDOM_INSTANCES = 3000  # random (law, u, v) instances of the broad search
EXP3_RANDOM_ATOMS = (2, 3)  # support sizes of random laws
EXP3_RANDOM_VALUE_BOUNDS = (-10.0, 5.0)  # atom range of random laws, loss units
EXP3_PROP33_X = (-10.0, -0.1, 60)  # grid (low, high, points) of x < 0
EXP3_PROP33_Y = (0.1, 10.0, 60)  # grid (low, high, points) of y > 0
EXP3_SHAPE_GRID = (-15.0, 5.0, 2001)  # grid (low, high, points) of the loss-shape checks
EXP3_IDENTITY_GRID = (0.01, 20.0, 200)  # grid (low, high, points) of |x| and y

# --- Experiment 4: optimized certainty equivalents (Section 3.3) ----------
EXP4_DIMENSIONS = (2, 3, 4, 5, 6)  # pool sizes of the IDC check of Example 3.7
EXP4_POOL_MAX_N = 6  # IPM compares n + 1 with n for n = 1..6
EXP4_WIDE_INSTANCES = 1000  # random wide-range laws of the IDC/IPM check of Example 3.7
EXP4_PROOF_Z = (-16.0, -12.0, -10.0, -8.0, 4.0)  # z of the Theorem 3.5 construction
EXP4_PROOF_LAMBDA = (0.6, 0.75, 0.9)  # lambda of v = (lambda, 1 - lambda)
EXP4_PROOF_P = (1e-1, 1e-2, 1e-3)  # probability of the atom z
EXP4_LIMIT_P = (1e-2, 1e-3, 1e-4, 1e-5)  # p -> 0 sequence of equation (3.8)
EXP4_RANDOM_INSTANCES = 2000  # random (law, u, v) instances of the broad search
EXP4_RANDOM_ATOMS = (2, 3)  # support sizes of random laws
EXP4_RANDOM_VALUE_BOUNDS = (-20.0, 5.0)  # atom range of random laws, loss units
EXP4_G_GRID = (-30.0, 20.0, 5001)  # grid (low, high, points) of g = l - x
EXP4_EX36_M_SEQUENCE = (-5.0, -10.0, -20.0, -40.0, -60.0)  # m -> -infinity
EXP4_DERIVATIVE_STEP = 1e-5  # finite-difference step of the C^2 check at 0

# --- Experiment 5: distortion risk measures (Section 4) -------------------
EXP5_RANDOM_ATOMS = (2, 3)  # support sizes of random laws
EXP5_RANDOM_VALUE_BOUNDS = (-5.0, 5.0)  # atom range of random laws, loss units
EXP5_PROOF_SAMPLES = 2_000_000  # Monte Carlo draws of each copy of Y_eta
EXP5_SEARCH_P = (0.01, 0.99, 99)  # grid (low, high, points) of Bernoulli p
EXP5_SEARCH_LAMBDA = (0.55, 0.95, 9)  # grid (low, high, points) of the larger weight
EXP5_RANDOM_INSTANCES = 3000  # random (law, u, v) instances of the broad search
EXP5_AXIOM_TRIALS = 50  # random laws for normalisation/monotonicity/cash/scaling checks
EXP5_PROOF_ETA = 0.05  # eta of the discrete analogue of (4.4) in the Theorem 4.2 proof
EXP5_PROOF_X_P_D = (0.5, 0.3, 0.1)  # (x, p, d) of the Theorem 4.2 proof
EXP5_PROOF_EPSILONS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)  # eps of u = (1-2eps, eps, eps), v = (1-2eps, 2eps, 0)
EXP5_ESSINF_SAMPLE_SIZES = (1_000, 10_000, 100_000, 200_000)  # sample-minimum bias study
# Lemma 4.1: atom mass r of B, uniform components (a_i, b_i, r_i), Bernoulli p.
EXP5_LEMMA_ATOM_MASS = 0.4
EXP5_LEMMA_UNIFORMS = ((-2.0, -1.0, 0.3), (1.0, 2.0, 0.3))
EXP5_LEMMA_P = 0.3
EXP5_LEMMA_EPSILONS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-6, 1e-8)

# --- Experiment 6: distribution-based functional (Example 5.1) ------------
EXP6_POOL_SIZES = (1, 2, 3)  # pool sizes of the exact Bernoulli(1/2) computation
EXP6_BERNOULLI_P = 0.5  # Example 5.1
EXP6_RANDOM_LAWS = 100  # random laws per class of D_2 status in the IDC check
EXP6_NONMEMBER_ATOMS = (2, 4)  # support sizes that no sum of two iid variables has
EXP6_SUMMAND_ATOMS = (2, 3)  # support sizes of the summand Z of members X = Z_1 + Z_2
EXP6_VALUE_BOUNDS = (-5.0, 5.0)  # atom range of random laws, loss units
EXP6_SHIFTS = (-3.0, 2.5)  # constants c of the cash-additivity check, loss units
EXP6_SCALES = (0.5, 4.0)  # factors of the positive-homogeneity check

# --- Experiment 7: moment-based functional (Example 5.2) ------------------
EXP7_BERNOULLI_P = (1, 3)  # Bernoulli probability as (numerator, denominator), Example 5.2
EXP7_WEIGHTS = ((1, 3), (2, 3))  # weights of Y as fractions, Example 5.2
EXP7_POOL_MAX_N = 10  # pool sizes n = 1..10
EXP7_RANDOM_WEIGHTS = 40  # unequal weight vectors per law for the IDC search
EXP7_BETA_SHAPE = (1.0, 4.0)  # skewed continuous loss Beta(a, b); negated for left skew
EXP7_MC_SAMPLES = 1_000_000  # Monte Carlo draws of each iid copy
EXP7_SHIFTS = (-3.0, 2.5)  # constants c of the cash-additivity check, loss units
EXP7_CURVE_POINTS = 41  # weights w_1 in [0, 1] of the two-asset curve
