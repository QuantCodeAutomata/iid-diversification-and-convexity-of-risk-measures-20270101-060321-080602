"""Loss functions, distortion functions and convex test functions of the paper."""

import numpy as np

from src import config

# --- convex losses ---------------------------------------------------------


def loss_square(x: np.ndarray) -> np.ndarray:
    """l(x) = x^2."""
    return np.square(x)


def loss_exp(x: np.ndarray) -> np.ndarray:
    """l(x) = e^x."""
    return np.exp(x)


def loss_positive_part(x: np.ndarray) -> np.ndarray:
    """l(x) = max(0, x)."""
    return np.maximum(x, 0.0)


def loss_expm1(x: np.ndarray) -> np.ndarray:
    """l(x) = e^x - 1: strictly increasing, convex, l(0) = 0, l(x) >= x."""
    return np.expm1(x)


def loss_expectile(x: np.ndarray) -> np.ndarray:
    """Convex two-slope loss with l(0) = 0 and l(x) >= x."""
    up, down = config.EXPECTILE_SLOPES
    return np.where(x > 0, up * x, down * x)


# --- non-convex losses -----------------------------------------------------


def loss_sin(x: np.ndarray) -> np.ndarray:
    """l(x) = sin(x)."""
    return np.sin(x)


def loss_double_well(x: np.ndarray) -> np.ndarray:
    """l(x) = x^4 - 2 x^2."""
    return np.square(x) * (np.square(x) - 2.0)


def loss_ex34(x: np.ndarray) -> np.ndarray:
    """l(x) = e^x - e^{x/2} + x/2 (Example 3.4)."""
    return np.exp(x) - np.exp(0.5 * x) + 0.5 * x


def loss_ex34_d1(x: np.ndarray) -> np.ndarray:
    """First derivative of the Example 3.4 loss."""
    return np.exp(x) - 0.5 * np.exp(0.5 * x) + 0.5


def loss_ex34_d2(x: np.ndarray) -> np.ndarray:
    """Second derivative of the Example 3.4 loss."""
    return np.exp(x) - 0.25 * np.exp(0.5 * x)


def loss_ex36(x: np.ndarray) -> np.ndarray:
    """l_0 of equation (3.12): e^x - 1 for x <= 0, x + x^2 e^{-x} / 2 for x > 0."""
    x = np.asarray(x, dtype=float)
    positive = np.maximum(x, 0.0)
    return np.where(
        x <= 0, np.expm1(np.minimum(x, 0.0)), positive + 0.5 * positive**2 * np.exp(-positive)
    )


def gap_ex36(x: np.ndarray) -> np.ndarray:
    """g_0(x) = l_0(x) - x, free of cancellation for large x."""
    x = np.asarray(x, dtype=float)
    positive = np.maximum(x, 0.0)
    negative = np.minimum(x, 0.0)
    return np.where(x <= 0, np.expm1(negative) - negative, 0.5 * positive**2 * np.exp(-positive))


def loss_ex36_d2(x: np.ndarray) -> np.ndarray:
    """Second derivative of l_0: e^x for x <= 0, (1 - 2x + x^2/2) e^{-x} for x > 0."""
    x = np.asarray(x, dtype=float)
    positive = np.maximum(x, 0.0)
    return np.where(
        x <= 0,
        np.exp(np.minimum(x, 0.0)),
        (1.0 - 2.0 * positive + 0.5 * positive**2) * np.exp(-positive),
    )


# --- distortion functions on [0, 1] ----------------------------------------


def distortion_sqrt(p: np.ndarray) -> np.ndarray:
    """Concave distortion h(p) = sqrt(p)."""
    return np.sqrt(p)


def distortion_cvar(p: np.ndarray, alpha: float = config.CVAR_ALPHA) -> np.ndarray:
    """Concave CVaR distortion h(p) = min(p / (1 - alpha), 1)."""
    return np.minimum(np.asarray(p) / (1.0 - alpha), 1.0)


def distortion_square(p: np.ndarray) -> np.ndarray:
    """Continuous non-concave (convex) distortion h(p) = p^2."""
    return np.square(p)


def distortion_essinf(p: np.ndarray) -> np.ndarray:
    """Discontinuous distortion h(p) = 1{p = 1} of Example 4.3."""
    return (np.asarray(p) >= 1.0).astype(float)


# --- convex test functions of the convex order ------------------------------

CONVEX_TEST_FUNCTIONS = (("x^2", loss_square), ("|x|", np.abs), ("exp(x)", loss_exp))
