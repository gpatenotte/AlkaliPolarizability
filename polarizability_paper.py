# Copyright (c) 2026 Gabriel E. Patenotte
# SPDX-License-Identifier: MIT
#
# Original code written by Gabriel E. Patenotte.
# Refactored and edited with assistance from Anthropic Claude (claude.ai).

"""
polarizability_paper.py
=======================
Minimal, well-documented computation of the complex dynamic polarizability
of an alkali atom, following the notation and formalism of:

    G. E. Patenotte, Y. Kim, S. Gebretsadkan, and K.-K. Ni,
    "Absence of Far-Detuned Attractive Optical Traps for Alkali Rydberg Atoms"
    (2026)

The polarizability of a fine-structure level |nLSJ> is decomposed into
scalar (κ=0), vector (κ=1), and tensor (κ=2) components via the
sum-over-states expression (Eq. 24):

    <nLSJ||α^(κ)||nLSJ> = e² Σ_{L'J'} A^κ_{LL'JJ'} Σ_{n'} γ^(κ)_{q} R²_{nLJ,n'L'J'}

where:
    A^κ  = angular factor    [Eq. 25]
    γ^(κ) = resonance factor  [Eq. 26 (conventional) or Eq. 45 (stable)]
    R    = radial matrix element <nLJ|r|n'L'J'>  [Eq. 27]

Two choices of resonance term are supported via the `conventional` keyword
(default False) in `polarizability`, `polarizability_array`, and
`print_polarizability`:

  Conventional [Eq. 26]:
      γ^(κ) = (2ω_q)/(ℏ(ω²−ω_q²)) × (δ_{κ,even} + (ω/ω_q) δ_{κ,1})
      i.e.  κ=0,2: 2ω_q/(ℏ(ω²−ω_q²))
            κ=1:   2ω  /(ℏ(ω²−ω_q²))

  Numerically stable ("insensitive") [Eq. 45, DEFAULT]:
      γ^(κ) = (2ω_q)/(ℏ(ω²−ω_q²)) × (ω_q/ω)^κ
      i.e.  κ=0: 2ω_q  /(ℏ(ω²−ω_q²))
            κ=1: 2ω_q²/(ℏω(ω²−ω_q²))
            κ=2: 2ω_q³/(ℏω²(ω²−ω_q²))

The stable form subtracts the analytically zero ω^{-1} (vector) and
ω^{-2} (tensor) contributions, eliminating catastrophic cancellation at
optical frequencies from near-degenerate microwave transitions.
Lifetime corrections follow Eqs. E5-E7 (stable) or their un-subtracted
counterparts (conventional).

Dependencies
------------
- ARC (Alkali Rydberg Calculator): energy levels, radial matrix elements,
  transition rates.  Install: pip install ARC-Alkali-Rydberg-Calculator
- NumPy, SciPy, SymPy (for Wigner symbols)

Usage
-----
    from polarizability_paper import polarizability, build_lifetime_cache, load_lifetime_cache

    # Build a lifetime cache (only needed once per atom/max_n)
    build_lifetime_cache("Cs", max_n=55, max_l=3, cache_path="Cs_lifetime_cache.json")

    # Compute complex polarizability at 1064 nm
    alpha_s, alpha_v, alpha_t = polarizability("Cs", n=54, l=0, j=0.5, wavelength_nm=1064.0)
"""

# =============================================================================
# Imports
# =============================================================================

import contextlib
import functools
import json
import os
import tempfile
import warnings
from datetime import datetime, timezone
from typing import Optional, Tuple

import numpy as np
from scipy.constants import hbar, c, e as e_charge, epsilon_0, m_e, pi

# Wigner symbols: prefer ARC's fast C implementation, fall back to SymPy
try:
    from arc.wigner import Wigner3j, Wigner6j
except ImportError:
    from sympy.physics.wigner import wigner_3j as _w3j, wigner_6j as _w6j
    def Wigner3j(*args):
        return float(_w3j(*args))
    def Wigner6j(*args):
        return float(_w6j(*args))


# =============================================================================
# Physical constants
# =============================================================================

a_0 = 5.29177210903e-11                          # Bohr radius [m]
ATOMIC_UNIT_POL = 4 * pi * epsilon_0 * a_0**3    # 1 a.u. of polarizability [C² s² / kg m³]

__all__ = [
    "polarizability",
    "polarizability_array",
    "build_lifetime_cache",
    "load_lifetime_cache",
    "print_polarizability",
    "angular_factor",
    "ATOMIC_UNIT_POL",
]


# =============================================================================
# ARC atom factory
# =============================================================================

# Supported alkali atoms in ARC and their minimum n for each l.
# The minimum n is determined by core-electron exclusion (no states exist below).
# For Cs: 6S, 6P, 5D, 4F are the lowest.  Higher l states start at l+1.
_MIN_N_TABLE = {
    "Cs":  {0: 6, 1: 6, 2: 5, 3: 4},
    "Rb":  {0: 5, 1: 5, 2: 4, 3: 4},
    "K":   {0: 4, 1: 4, 2: 3, 3: 4},
    "Na":  {0: 3, 1: 3, 2: 3, 3: 4},
    "Li6": {0: 2, 1: 2, 2: 3, 3: 4},
    "Li7": {0: 2, 1: 2, 2: 3, 3: 4},
}


@functools.lru_cache(maxsize=None)
def _get_arc_atom(atom_name: str):
    """Return an ARC atom instance for the given species name (cached)."""
    import arc
    atoms = {
        "Cs": arc.Cesium,
        "Rb": arc.Rubidium,
        "Rb85": arc.Rubidium85,
        "K":  arc.Potassium,
        "K39": arc.Potassium39,
        "K40": arc.Potassium40,
        "Na": arc.Sodium,
        "Li6": arc.Lithium6,
        "Li7": arc.Lithium7,
    }
    if atom_name not in atoms:
        raise ValueError(f"Unknown atom '{atom_name}'. Supported: {list(atoms.keys())}")
    # Suppress ARC's verbose stdout/stderr during initialization
    with open(os.devnull, 'w') as devnull, \
         contextlib.redirect_stdout(devnull), \
         contextlib.redirect_stderr(devnull), \
         warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atom = atoms[atom_name]()
    return atom


def _min_n_for_l(atom_name: str, l: int) -> int:
    """Minimum principal quantum number for orbital angular momentum l.

    Determined by the core structure of the alkali atom: states with n below
    this value do not exist because they are occupied by core electrons.
    Falls back to l+1 for high l (hydrogen-like).
    """
    table = _MIN_N_TABLE.get(atom_name, {})
    return table.get(l, l + 1)


# =============================================================================
# Angular factor A^κ_{LL'JJ'}   [Eq. 25]
# =============================================================================

def angular_factor(kappa: int, L: int, J: float, Lp: int, Jp: float, S: float = 0.5) -> float:
    """
    Angular coupling factor for tensor rank κ  [Eq. 25 of the paper].

        A^κ_{LL'JJ'} = √(2κ+1) (-1)^{κ+J+J'} (2J+1)(2J'+1)(2L+1)(2L'+1)
                        × {1  1  κ } {L  J  S } {L' J' S } (L  1 L') (L' 1 L )
                          {J  J  J'} {J' L' 1 } {J  L  1 } (0  0  0) (0  0  0)

    Parameters
    ----------
    kappa : 0, 1, or 2  —  tensor rank (scalar, vector, tensor)
    L, J  : quantum numbers of the initial level |nLSJ>
    Lp, Jp : quantum numbers of the virtual level |n'L'SJ'>
    S     : spin quantum number (0.5 for alkali atoms)

    Returns
    -------
    float : the angular factor (zero if selection rules are violated)
    """
    prefactor = np.sqrt(2*kappa + 1) * ((-1)**(kappa + J + Jp))
    degeneracy = (2*J + 1) * (2*Jp + 1) * (2*L + 1) * (2*Lp + 1)

    w6j_1 = Wigner6j(1, 1, kappa, J, J, Jp)
    w6j_2 = Wigner6j(L, J, S, Jp, Lp, 1)
    w6j_3 = Wigner6j(Lp, Jp, S, J, L, 1)

    w3j_1 = Wigner3j(L, 1, Lp, 0, 0, 0)
    w3j_2 = Wigner3j(Lp, 1, L, 0, 0, 0)

    return prefactor * degeneracy * w6j_1 * w6j_2 * w6j_3 * w3j_1 * w3j_2


# =============================================================================
# Reduced matrix element of the reference operator O^(κ)   [Eqs. B3-B5]
# =============================================================================

def _reduced_matrix_element_O(kappa: int, J: float) -> float:
    """
    Reduced matrix element <J||O^(κ)||J> for the reference operators used
    to define α_s, α_v, α_t  [Eqs. B3-B5]:

        κ=0:  O^(0) = I^(0)     → <J||I^(0)||J> = √(2J+1)
        κ=1:  O^(1) = J^(1)     → <J||J^(1)||J> = √(2J+1) √(J(J+1))
        κ=2:  O^(2) = [J⊗J]^(2) → <J||[J⊗J]^(2)||J> = (1/2)√6 × √((2J+3)!/(2J-2)!)
    """
    if kappa == 0:
        return np.sqrt(2*J + 1)
    elif kappa == 1:
        return np.sqrt(2*J + 1) * np.sqrt(J * (J + 1))
    elif kappa == 2:
        if J < 1:
            return 0.0
        # (2J+3)! / (2J-2)! = (2J+3)(2J+2)(2J+1)(2J)(2J-1)
        product = (2*J+3) * (2*J+2) * (2*J+1) * (2*J) * (2*J-1)
        return 0.5 * np.sqrt(6) * np.sqrt(product)
    raise ValueError(f"kappa must be 0, 1, or 2, got {kappa}")


# =============================================================================
# Input validation
# =============================================================================

def _validate_quantum_numbers(n: int, l: int, j: float) -> None:
    """Raise ValueError with a clear message if (n, l, j) are unphysical.

    Checks:
    - n is a positive integer
    - l is a non-negative integer with l < n
    - j is l ± 1/2 with j ≥ 1/2
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if not isinstance(l, (int, np.integer)) or l < 0:
        raise ValueError(f"l must be a non-negative integer, got {l!r}")
    if l >= n:
        raise ValueError(f"l must be < n, got l={l}, n={n}")
    valid_j = {v for v in (l - 0.5, l + 0.5) if v >= 0.5}
    if j not in valid_j:
        raise ValueError(
            f"j must be l±1/2 with j≥1/2 (expected one of {valid_j}), got j={j}"
        )


# =============================================================================
# Resonance term γ^(κ)_q(ω)
# =============================================================================

def _resonance_term_real(kappa: int, omega: np.ndarray, omega_q: np.ndarray) -> np.ndarray:
    """
    Numerically stable ("insensitive") resonance term for REAL polarizability
    [Eq. 45], valid for all κ:

        γ^(κ)_q(ω) = (2 ω_q) / (ℏ (ω² - ω_q²)) × (ω_q / ω)^κ

    This is obtained from the original expression [Eq. 26] by subtracting
    the analytically zero terms (ω^{-1} for κ=1, ω^{-2} for κ=2).
    The factor (ω_q/ω)^κ suppresses large contributions from near-degenerate
    microwave transitions, which would otherwise cause catastrophic cancellation.

    Parameters
    ----------
    kappa : tensor rank (0, 1, or 2)
    omega : optical angular frequency [rad/s], shape (N_freq,) or broadcastable
    omega_q : transition angular frequency ω_q = (E_q - E_0)/ℏ [rad/s]

    Returns
    -------
    γ^(κ) in units of [1 / (J·s)]  (to be multiplied by e² R² to get polarizability)
    """
    denom = hbar * (omega**2 - omega_q**2)
    # Protect against exact resonance (should not happen in practice)
    denom = np.where(np.abs(denom) < 1e-50, 1e-50, denom)
    return (2.0 * omega_q / denom) * (omega_q / omega)**kappa


def _resonance_term_real_conventional(kappa: int, omega: np.ndarray,
                                      omega_q: np.ndarray) -> np.ndarray:
    """
    Conventional resonance term for the REAL polarizability [Eq. 26]:

        γ^(κ)_q(ω) = (2 ω_q) / (ℏ (ω² - ω_q²)) × (δ_{κ,even} + (ω/ω_q) δ_{κ,1})

    Explicitly by rank:

        κ=0:  2 ω_q / (ℏ (ω² - ω_q²))      — finite constant as ω → 0
        κ=1:  2 ω   / (ℏ (ω² - ω_q²))      — zero as ω → 0 (ω in numerator)
        κ=2:  2 ω_q / (ℏ (ω² - ω_q²))      — finite constant as ω → 0

    At optical frequencies, near-degenerate microwave transitions (small ω_q)
    contribute terms of order 2/(ℏ ω) for κ=1 and 2/( ℏ ω²) for κ=2 that must
    nearly cancel across the sum, causing catastrophic cancellation.  Use
    _resonance_term_real (the numerically stable form) to avoid this.

    Parameters
    ----------
    kappa   : tensor rank (0, 1, or 2)
    omega   : optical angular frequency [rad/s], broadcastable shape
    omega_q : transition angular frequency ω_q = (E_q - E_0)/ℏ [rad/s]

    Returns
    -------
    γ^(κ) in units of [1 / (J·s)]
    """
    denom = hbar * (omega**2 - omega_q**2)
    denom = np.where(np.abs(denom) < 1e-50, 1e-50, denom)

    if kappa == 0 or kappa == 2:
        return 2.0 * omega_q / denom          # δ_{κ,even} = 1
    elif kappa == 1:
        return 2.0 * omega / denom            # (ω/ω_q) × 2ω_q/denom = 2ω/denom
    else:
        raise ValueError(f"kappa must be 0, 1, or 2, got {kappa}")


def _resonance_term_complex(kappa: int, omega: np.ndarray,
                            omega_q: np.ndarray, Gamma_q: np.ndarray) -> np.ndarray:
    """
    Complex insensitive resonance terms with finite-lifetime correction
    [Corrected Eqs. E5–E7].

    Each expression is obtained by substituting ω_q → ω_qc ≡ ω_q − iΓ_q/2
    in the conventional resonance term [Eq. 26], then subtracting the
    analytically zero terms that cause numerical instability when far detuned.

    Define the complex transition frequency and intermediate real scalars:

        ω_qc = ω_q − i Γ_q/2
        χ = ω² − ω_q² − Γ_q²/4
        ρ = ω² − ω_q² + Γ_q²/4
        σ = ω² + ω_q² + Γ_q²/4
        ζ = ρ² + ω_q² Γ_q²

    Note: χ, ρ, σ, ζ are built from the REAL ω_q (not ω_qc); only the
    numerator of the substituted expression uses the complex ω_qc.

    κ=0 [Eq. E5]:
        γ^(0) = 2 ω_qc / (ℏ(ω² − ω_qc²))
              = 2 [ ω_q χ/(ℏζ) − i Γ_q σ/(2ℏζ) ]

    κ=1 [Eq. E6]:
        γ^(1) = 2ω / (ℏ(ω² − ω_qc²)) − 2/(ℏω)          ← subtract zero term
              = 2 [ (ωρ/(ℏζ) − 1/(ℏω)) − i ωω_q Γ_q/(ℏζ) ]

    κ=2 [Eq. E7]:
        γ^(2) = 2ω_qc/(ℏ(ω²−ω_qc²)) − 2ω_q/(ℏω²)       ← subtract zero term
              = 2 [ (ω_q χ/(ℏζ) − ω_q/(ℏω²)) − i Γ_q σ/(2ℏζ) ]

    The subtracted zero terms (2/(ℏω) for κ=1, 2ω_q/(ℏω²) for κ=2) use the
    REAL transition frequency ω_q, because they are derived from the first
    non-vanishing term of the Neumann series expansion at ω_q = 0, which
    involves only real atomic energies.

    At Γ_q = 0 all three expressions reduce exactly to _resonance_term_real,
    confirming consistency.

    Parameters
    ----------
    kappa   : tensor rank (0, 1, or 2)
    omega   : optical angular frequency [rad/s], broadcastable shape
    omega_q : real transition angular frequency ω_q = (E_q − E_0)/ℏ [rad/s]
    Gamma_q : spontaneous decay rate of the virtual level [rad/s]

    Returns
    -------
    Complex γ^(κ) in units of [1/(J·s)]
    """
    omega_qc = omega_q - 1j * (Gamma_q / 2.0)           # complex transition freq

    denom = hbar * (omega**2 - omega_qc**2)
    denom = np.where(np.abs(denom) < 1e-100, 1e-100 + 0j, denom)

    fac = 2.0 * omega_qc / denom    # = 2ω_qc / (ℏ(ω² − ω_qc²))

    if kappa == 0:
        # Eq. E5: no zero-term subtraction needed
        return fac

    elif kappa == 1:
        # Eq. E6: subtract the analytically-zero ω^{-1} term  2/(ℏω)
        # Algebraically: 2ω/(ℏ(ω²−ω_qc²)) − 2/(ℏω) = 2ω_qc²/(ℏω(ω²−ω_qc²))
        # but the subtraction form is written explicitly for clarity.
        return 2.0 * omega / denom - 2.0 / (hbar * omega)

    elif kappa == 2:
        # Eq. E7: subtract the analytically-zero ω^{-2} term  2ω_q/(ℏω²)
        # The zero term uses the REAL ω_q (not complex ω_qc), because it
        # originates from real atomic energies in the Neumann expansion.
        # This differs from (2ω_qc/denom)×(ω_qc/ω)² by −iΓ_q/(ℏω²).
        return fac - 2.0 * omega_q / (hbar * omega**2)

    else:
        raise ValueError(f"kappa must be 0, 1, or 2, got {kappa}")


def _resonance_term_complex_conventional(kappa: int, omega: np.ndarray,
                                         omega_q: np.ndarray,
                                         Gamma_q: np.ndarray) -> np.ndarray:
    """
    Conventional complex resonance term with finite-lifetime correction.

    Obtained by substituting ω_q → ω_qc ≡ ω_q − iΓ_q/2 in the conventional
    real formula [Eq. 26], WITHOUT subtracting any analytically zero terms:

        κ=0:  2 ω_qc / (ℏ (ω² - ω_qc²))
        κ=1:  2 ω    / (ℏ (ω² - ω_qc²))
        κ=2:  2 ω_qc / (ℏ (ω² - ω_qc²))

    Unlike the stable complex terms (_resonance_term_complex), no zero-term
    subtraction is performed, so catastrophic cancellation can occur in the
    far-detuned regime at optical frequencies.  Intended for comparison and
    validation against the stable formula.

    At Γ_q = 0 this reduces exactly to _resonance_term_real_conventional.

    Parameters
    ----------
    kappa   : tensor rank (0, 1, or 2)
    omega   : optical angular frequency [rad/s], broadcastable shape
    omega_q : real transition angular frequency ω_q = (E_q − E_0)/ℏ [rad/s]
    Gamma_q : spontaneous decay rate of the virtual level [rad/s]

    Returns
    -------
    Complex γ^(κ) in units of [1/(J·s)]
    """
    omega_qc = omega_q - 1j * (Gamma_q / 2.0)

    denom = hbar * (omega**2 - omega_qc**2)
    denom = np.where(np.abs(denom) < 1e-100, 1e-100 + 0j, denom)

    if kappa == 0 or kappa == 2:
        return 2.0 * omega_qc / denom
    elif kappa == 1:
        return 2.0 * omega / denom
    else:
        raise ValueError(f"kappa must be 0, 1, or 2, got {kappa}")


# =============================================================================
# Transition data collection
# =============================================================================

# Module-level cache: (atom_name, n, l, 2j, max_n) → list of
# (omega_q, A^0, A^1, A^2, R², np_, lp, jp) tuples.
# Storing the virtual-state quantum numbers (np_, lp, jp) alongside the
# structural data allows Gamma_q to be filled in on each call without
# repeating the expensive ARC radial matrix element computation.
_transitions_cache: dict = {}


def _collect_transitions(atom_name: str, n: int, l: int, j: float,
                         max_n: int = 550, lifetime_cache: Optional[dict] = None):
    """
    Collect all dipole-allowed transitions |nLJ> → |n'L'J'> and precompute
    the angular factors, radial matrix elements, transition frequencies,
    and (optionally) decay rates.

    Selection rules enforced (electric dipole, E1):
        ΔL = ±1       (parity change)
        |ΔJ| ≤ 1      (triangle rule for J' = L' ± 1/2)

    Assumptions
    -----------
    - Sum over bound states only; continuum contributions are neglected.
      For far-detuned optical fields the continuum is a small correction
      because the dominant transitions are between adjacent Rydberg levels.
    - max_n = 550 by default.  For Rydberg states (n > 30) the polarizability
      typically converges well before n' = 300.
    - Radial matrix elements are from ARC, which uses model potentials
      with quantum defect corrections appropriate for alkali atoms.
    - Spin S = 1/2 is assumed (alkali atom, single valence electron).

    Parameters
    ----------
    atom_name : e.g. "Cs", "Rb"
    n, l, j   : quantum numbers of the initial level
    max_n     : maximum principal quantum number in the sum over states
    lifetime_cache : dict mapping "n_l_j" → Gamma_rad_per_s (decay rate in rad/s).
                     If None, imaginary part is not computed (Gamma set to 0).

    Returns
    -------
    transitions : np.ndarray of shape (N_transitions, 6)
        columns: [omega_q, A^0, A^1, A^2, R², Gamma_q]
        omega_q in rad/s, R² in (C·m)² = (e·r_SI)², Gamma_q in rad/s
    """
    # --- Structural data (expensive): compute once, cache forever ----------
    cache_key = (atom_name, n, l, int(2 * j), max_n)

    if cache_key not in _transitions_cache:
        atom = _get_arc_atom(atom_name)
        E_i = atom.getEnergy(n, l, j) * e_charge   # [J]

        rows = []   # (omega_q, A0, A1, A2, R_sq, np_, lp, jp)

        for lp in [l - 1, l + 1]:
            if lp < 0:
                continue

            for jp in [lp - 0.5, lp + 0.5]:
                if jp < 0.5:
                    continue
                if abs(jp - j) > 1.001:
                    continue

                A = {}
                any_nonzero = False
                for kappa in [0, 1, 2]:
                    A[kappa] = angular_factor(kappa, l, j, lp, jp)
                    if A[kappa] != 0.0:
                        any_nonzero = True
                if not any_nonzero:
                    continue

                n_start = max(_min_n_for_l(atom_name, lp), lp + 1)
                for np_ in range(n_start, max_n):
                    try:
                        E_q = atom.getEnergy(np_, lp, jp) * e_charge
                        omega_q = (E_q - E_i) / hbar
                        r_au = atom.getRadialMatrixElement(n, l, j, np_, lp, jp)
                        r_si = r_au * a_0
                        R_sq = (e_charge * r_si)**2
                        rows.append((omega_q, A[0], A[1], A[2], R_sq, np_, lp, jp))
                    except Exception:
                        continue

        if not rows:
            raise RuntimeError(
                f"No valid transitions found for {atom_name} ({n}, {l}, {j}). "
                f"Check that ARC supports this state."
            )
        _transitions_cache[cache_key] = rows

    # --- Fill in Gamma_q (cheap: dict lookups only) -----------------------
    rows = _transitions_cache[cache_key]
    unconverged = []
    result = []

    for (omega_q, A0, A1, A2, R_sq, np_, lp, jp) in rows:
        Gamma_q = 0.0
        if lifetime_cache is not None:
            entry = lifetime_cache.get(f"{np_}_{lp}_{jp}", {})
            if entry.get("converged") is False:
                unconverged.append(f"{np_}_{lp}_{jp}")
            Gamma_q = entry.get("Gamma_rad_per_s") or 0.0
        result.append([omega_q, A0, A1, A2, R_sq, Gamma_q])

    if unconverged:
        warnings.warn(
            f"{len(unconverged)} virtual state(s) have unconverged decay rates in "
            f"the lifetime cache; the imaginary polarizability may be inaccurate. "
            f"First few: {unconverged[:5]}{'...' if len(unconverged) > 5 else ''}",
            RuntimeWarning,
            stacklevel=3,
        )

    return np.array(result)


# =============================================================================
# Irreducible → scalar/vector/tensor conversion   [Eqs. B6-B8]
# =============================================================================

def _svt_from_irreducible(alpha_0, alpha_1, alpha_2, j: float):
    """
    Convert irreducible tensor components α^(κ) to the physical
    scalar (α_s), vector (α_v), and tensor (α_t) polarizabilities [Eqs. B6-B8].

    Works for both scalar inputs (single wavelength) and array inputs
    (wavelength sweep).  Returns values in the same units as the inputs.

        α_s = (1/√3) α^(0) / <J||I^(0)||J>              [Eq. B6]
        α_v = -(2J/√2) α^(1) / <J||J^(1)||J>            [Eq. B7]
        α_t = -(1/6) 2J(2J-1) α^(2) / <J||[J⊗J]^(2)||J> [Eq. B8]

    α_v is zero for J = 0 (no angular momentum to orient).
    α_t is zero for J < 1 (no quadrupole moment).
    """
    O_0 = _reduced_matrix_element_O(0, j)
    alpha_s = (1.0 / np.sqrt(3)) * alpha_0 / O_0

    O_1 = _reduced_matrix_element_O(1, j)
    alpha_v = (-(2*j / np.sqrt(2)) * alpha_1 / O_1) if O_1 != 0.0 else alpha_0 * 0

    O_2 = _reduced_matrix_element_O(2, j)
    alpha_t = (-(1.0/6.0) * 2*j * (2*j - 1) * alpha_2 / O_2) if O_2 > 0.0 else alpha_0 * 0

    return alpha_s, alpha_v, alpha_t


# =============================================================================
# Core polarizability computation   [Eqs. 24, B6-B8]
# =============================================================================

def _compute_alpha_kappa(kappa: int, omega: np.ndarray,
                         transitions: np.ndarray,
                         use_complex: bool,
                         conventional: bool = False) -> np.ndarray:
    """
    Compute the reduced matrix element <nLSJ||α^(κ)||nLSJ> for a single
    tensor rank κ at each frequency in omega.

    Implements Eq. 24:
        α^(κ) = e² Σ_{L'J'} A^κ  Σ_{n'} γ^(κ)_q  R²_{nLJ,n'L'J'}

    The factor e² is already absorbed into R² = (e·r)².

    Parameters
    ----------
    kappa : 0, 1, or 2
    omega : angular frequency array, shape (N_freq,)
    transitions : output of _collect_transitions, shape (N_trans, 6)
    use_complex : if True, use lifetime-corrected resonance terms
    conventional : if True, use the conventional resonance term [Eq. 26];
                   if False (default), use the numerically stable form [Eq. 45]

    Returns
    -------
    α^(κ) : complex or real array, shape (N_freq,)
    """
    # Unpack transition data with broadcasting: (N_trans, 1) vs (1, N_freq)
    omega_q = transitions[:, 0][:, np.newaxis]    # (N_trans, 1)
    A_kappa = transitions[:, 1 + kappa][:, np.newaxis]
    R_sq    = transitions[:, 4][:, np.newaxis]
    Gamma_q = transitions[:, 5][:, np.newaxis]
    omega_  = omega[np.newaxis, :]                 # (1, N_freq)

    if use_complex:
        if conventional:
            gamma = _resonance_term_complex_conventional(kappa, omega_, omega_q, Gamma_q)
        else:
            gamma = _resonance_term_complex(kappa, omega_, omega_q, Gamma_q)
    else:
        if conventional:
            gamma = _resonance_term_real_conventional(kappa, omega_, omega_q)
        else:
            gamma = _resonance_term_real(kappa, omega_, omega_q)

    # Sum over all transitions:  Σ A^κ × γ^(κ) × R²
    return np.sum(A_kappa * gamma * R_sq, axis=0)


def polarizability(atom_name: str, n: int, l: int, j: float,
                   wavelength_nm: float,
                   max_n: int = 550,
                   cache_path: Optional[str] = None,
                   conventional: bool = False,
                   ) -> Tuple[complex, complex, complex]:
    """
    Compute the complex scalar, vector, and tensor polarizabilities of an
    alkali atom in state |nLSJ> at a given optical wavelength.

    This is the main user-facing function.  It returns the three polarizability
    components α_s, α_v, α_t in SI units [C² s² / (kg m³)].  Divide by
    ATOMIC_UNIT_POL to convert to atomic units.

    The computation follows the sum-over-states formalism of the paper:
    1. Collect all E1-allowed transitions up to max_n  [Eq. 24]
    2. Evaluate the resonance terms γ^(κ)  [Eqs. 26 or 45, with Eqs. E5-E7]
    3. Convert from α^(κ) to α_s, α_v, α_t  [Eqs. B6-B8]

    Parameters
    ----------
    atom_name    : Alkali species, e.g. "Cs", "Rb", "K", "Na", "Li"
    n, l, j      : Quantum numbers of the fine-structure level |nLSJ>
    wavelength_nm : Optical wavelength in nanometers
    max_n        : Maximum principal quantum number in the sum over states.
                   Default 550.  Convergence should be checked by the user.
    cache_path   : Path to a lifetime cache JSON file (built by build_lifetime_cache).
                   If provided, the imaginary polarizability is computed.
                   If None, only the real part is returned (Gamma = 0 for all states).
    conventional : If True, use the conventional resonance term [Eq. 26]:
                       γ^(κ) = (2ω_q)/(ℏ(ω²−ω_q²)) × (δ_{κ,even} + (ω/ω_q)δ_{κ,1})
                   If False (default), use the numerically stable form [Eq. 45]:
                       γ^(κ) = (2ω_q)/(ℏ(ω²−ω_q²)) × (ω_q/ω)^κ
                   The stable form avoids catastrophic cancellation at optical
                   frequencies from near-degenerate microwave transitions.

    Returns
    -------
    (alpha_s, alpha_v, alpha_t) : tuple of complex numbers in SI units
        alpha_s = scalar polarizability   [Eq. B6]
        alpha_v = vector polarizability   [Eq. B7]
        alpha_t = tensor polarizability   [Eq. B8]

    Notes
    -----
    - The scalar polarizability determines the state-independent light shift:
          δE_scalar = -(E²/4) α_s

    - The vector polarizability produces a fictitious magnetic field [Eq. 6]:
          B_fict ∝ α_v |E|² c / (2J)
      It requires circularly polarized light (c ≠ 0) and J ≥ 1/2.

    - The tensor polarizability requires J ≥ 1 and produces an m_J-dependent
      shift proportional to 3m_J² - J(J+1).

    - Far from resonance, α_s ≈ α_ponderomotive = -e²/(m_e ω²), while
      α_v ~ ω^{-3} and α_t ~ ω^{-4} are negligible [Sections VID, VIE].
    """
    _validate_quantum_numbers(n, l, j)

    # Optical angular frequency
    omega = np.array([2 * pi * c / (wavelength_nm * 1e-9)])

    # Load lifetime cache if provided
    lifetime_cache = None
    if cache_path is not None:
        lifetime_cache = load_lifetime_cache(cache_path)
    use_complex = (lifetime_cache is not None)

    # Collect transition data
    transitions = _collect_transitions(atom_name, n, l, j,
                                       max_n=max_n,
                                       lifetime_cache=lifetime_cache)

    # Compute α^(κ) for each rank [Eq. 24]
    alpha_0 = _compute_alpha_kappa(0, omega, transitions, use_complex, conventional)[0]
    alpha_1 = _compute_alpha_kappa(1, omega, transitions, use_complex, conventional)[0]
    alpha_2 = _compute_alpha_kappa(2, omega, transitions, use_complex, conventional)[0]

    # Convert to α_s, α_v, α_t  [Eqs. B6-B8]
    alpha_s, alpha_v, alpha_t = _svt_from_irreducible(alpha_0, alpha_1, alpha_2, j)

    return complex(alpha_s), complex(alpha_v), complex(alpha_t)


def polarizability_array(atom_name: str, n: int, l: int, j: float,
                         wavelengths_nm: np.ndarray,
                         max_n: int = 550,
                         cache_path: Optional[str] = None,
                         conventional: bool = False,
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized version of `polarizability` for an array of wavelengths.

    Collects transition data once, then evaluates the polarizability at all
    wavelengths simultaneously using NumPy broadcasting.  Much faster than
    calling `polarizability` in a loop.

    Parameters
    ----------
    atom_name      : Alkali species
    n, l, j        : Quantum numbers of |nLSJ>
    wavelengths_nm : 1-D array of wavelengths in nanometers
    max_n          : Maximum n in sum over states (default 550)
    cache_path     : Path to lifetime cache (optional)
    conventional   : If True, use the conventional resonance term [Eq. 26];
                     if False (default), use the numerically stable form [Eq. 45].
                     See `polarizability` for a full description.

    Returns
    -------
    (alpha_s, alpha_v, alpha_t) : tuple of complex arrays, shape (N_wavelengths,)
        In SI units.  Divide by ATOMIC_UNIT_POL for atomic units.
    """
    _validate_quantum_numbers(n, l, j)

    wavelengths_nm = np.atleast_1d(np.asarray(wavelengths_nm, dtype=float))
    omegas = 2 * pi * c / (wavelengths_nm * 1e-9)

    lifetime_cache = None
    if cache_path is not None:
        lifetime_cache = load_lifetime_cache(cache_path)
    use_complex = (lifetime_cache is not None)

    transitions = _collect_transitions(atom_name, n, l, j,
                                       max_n=max_n,
                                       lifetime_cache=lifetime_cache)

    alpha_0 = _compute_alpha_kappa(0, omegas, transitions, use_complex, conventional)
    alpha_1 = _compute_alpha_kappa(1, omegas, transitions, use_complex, conventional)
    alpha_2 = _compute_alpha_kappa(2, omegas, transitions, use_complex, conventional)

    return _svt_from_irreducible(alpha_0, alpha_1, alpha_2, j)


# =============================================================================
# Lifetime cache: build and load
# =============================================================================

def load_lifetime_cache(cache_path: str) -> dict:
    """
    Load a pre-built lifetime cache from a JSON file.

    Returns the "states" sub-dictionary mapping "n_l_j" keys to entries
    containing at minimum {"Gamma_rad_per_s": float}.

    Raises FileNotFoundError if the cache does not exist.
    """
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"Lifetime cache not found at '{cache_path}'.\n"
            f"Build one with:  build_lifetime_cache(atom_name, max_n, cache_path=...)"
        )
    with open(cache_path, "r") as f:
        data = json.load(f)
    return data["states"]


def build_lifetime_cache(atom_name: str,
                         max_n: int = 55,
                         max_l: int = 3,
                         cache_path: Optional[str] = None,
                         n_headroom_fast: int = 20,
                         n_headroom_slow: int = 40,
                         convergence_tol: float = 1e-4,
                         force: bool = False,
                         verbose: bool = True):
    """
    Build a JSON cache of radiative decay rates Γ (rad/s) for all
    fine-structure levels of the specified alkali atom.

    The cache enables computation of the imaginary polarizability, which
    encodes scattering and absorption rates.

    For each level |n L J>, the total spontaneous decay rate is:

        Γ = Σ_{n'L'J'} A_{n'L'J' → nLJ}

    where A is the Einstein A coefficient (transition rate) summed over
    all dipole-allowed downward transitions.

    Convergence test
    ----------------
    For each state, Γ is computed twice:
        1. With n_max = n + n_headroom_fast  (default 20)
        2. With n_max = n + n_headroom_slow  (default 40)
    The state is marked converged if |Γ₂ - Γ₁| / max(Γ₁, 1e-30) < convergence_tol.

    Parameters
    ----------
    atom_name : Alkali species (e.g. "Cs", "Rb")
    max_n     : Maximum principal quantum number to include
    max_l     : Maximum orbital quantum number (default 3 → S, P, D, F)
    cache_path : Output JSON file path.  Defaults to "{atom}_lifetime_cache.json"
    n_headroom_fast, n_headroom_slow : headroom for convergence test
    convergence_tol : fractional tolerance for convergence
    force     : If True, recompute states already in cache
    verbose   : Print progress
    """
    if cache_path is None:
        cache_path = f"{atom_name}_lifetime_cache.json"

    # Load existing cache or create new
    if os.path.exists(cache_path) and not force:
        try:
            with open(cache_path, "r") as f:
                cache = json.load(f)
        except (json.JSONDecodeError, ValueError):
            cache = {
                "metadata": {
                    "atom": atom_name,
                    "max_n": max_n,
                    "max_L": max_l,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "code_version": 1,
                },
                "states": {},
            }
    else:
        cache = {
            "metadata": {
                "atom": atom_name,
                "max_n": max_n,
                "max_L": max_l,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "code_version": 1,
            },
            "states": {},
        }

    atom = _get_arc_atom(atom_name)
    S = 0.5

    # Enumerate all states
    states_to_compute = []
    for l_val in range(0, max_l + 1):
        n_start = _min_n_for_l(atom_name, l_val)
        for n_val in range(n_start, max_n + 1):
            for dj in [-0.5, 0.5]:
                j_val = l_val + dj
                if j_val < 0.5:
                    continue
                key = f"{n_val}_{l_val}_{j_val}"
                if key not in cache["states"] or force:
                    states_to_compute.append((n_val, l_val, j_val))

    if not states_to_compute:
        if verbose:
            print(f"All states already cached in {cache_path}.  Use force=True to recompute.")
        return

    if verbose:
        print(f"Computing decay rates for {len(states_to_compute)} states of {atom_name}...")

    for idx, (n_val, l_val, j_val) in enumerate(states_to_compute):
        key = f"{n_val}_{l_val}_{j_val}"

        try:
            rate1 = _compute_decay_rate(atom, atom_name, n_val, l_val, j_val, n_headroom_fast)
            rate2 = _compute_decay_rate(atom, atom_name, n_val, l_val, j_val, n_headroom_slow)
        except Exception as err:
            cache["states"][key] = {
                "n": n_val, "l": l_val, "j": j_val,
                "Gamma_rad_per_s": None,
                "converged": False,
                "error": str(err),
            }
            continue

        if rate1 == 0 and rate2 == 0:
            # Ground state or state with no downward transitions
            cache["states"][key] = {
                "n": n_val, "l": l_val, "j": j_val,
                "Gamma_rad_per_s": 0.0,
                "converged": True,
            }
        else:
            frac = abs(rate2 - rate1) / max(rate1, 1e-30)
            cache["states"][key] = {
                "n": n_val, "l": l_val, "j": j_val,
                "Gamma_rad_per_s": rate2,
                "tau_s": 1.0 / rate2 if rate2 > 0 else None,
                "converged": bool(frac < convergence_tol),
            }

        if verbose and (idx + 1) % 20 == 0:
            print(f"  [{idx+1}/{len(states_to_compute)}] computed ({n_val},{l_val},{j_val})")

    # Save
    cache["metadata"]["max_n"] = max_n
    cache["metadata"]["max_L"] = max_l
    cache["metadata"]["last_updated_utc"] = datetime.now(timezone.utc).isoformat()

    dir_ = os.path.dirname(os.path.abspath(cache_path)) or "."
    with tempfile.NamedTemporaryFile("w", dir=dir_, delete=False, suffix=".tmp") as tf:
        json.dump(cache, tf, indent=2)
        tmp_path = tf.name
    os.replace(tmp_path, cache_path)

    if verbose:
        n_ok = sum(1 for s in cache["states"].values() if s.get("converged"))
        print(f"Done. {len(cache['states'])} states saved to {cache_path} "
              f"({n_ok} converged).")


def _compute_decay_rate(atom, atom_name: str, n: int, l: int, j: float,
                        n_headroom: int) -> float:
    """
    Compute the total radiative decay rate Γ (rad/s) for state |nLJ> by
    summing Einstein A coefficients over all dipole-allowed downward transitions.

        Γ_{nLJ} = Σ_{n'L'J'  (E_{n'}<E_n)} A(nLJ → n'L'J')

    Parameters
    ----------
    atom : ARC atom instance
    atom_name : species string (for _min_n_for_l lookup)
    n, l, j : quantum numbers
    n_headroom : include transitions to states up to n + n_headroom
                 (needed for decay to higher-n states with lower l that
                 can have lower energy due to quantum defects)

    Returns
    -------
    Total decay rate in rad/s (= 1/lifetime)
    """
    E_i = atom.getEnergy(n, l, j)   # eV
    total_rate = 0.0

    for lp in [l - 1, l + 1]:
        if lp < 0:
            continue
        for jp in [lp - 0.5, lp + 0.5]:
            if jp < 0.5 or abs(jp - j) > 1.001:
                continue

            n_lo = max(lp + 1, _min_n_for_l(atom_name, lp))
            n_hi = n + n_headroom

            for np_ in range(n_lo, n_hi + 1):
                try:
                    E_f = atom.getEnergy(np_, lp, jp)
                    if E_f >= E_i:    # only downward transitions
                        continue
                    rate = atom.getTransitionRate(n, l, j, np_, lp, jp)
                    if rate > 0:
                        total_rate += rate
                except Exception:
                    continue

    return total_rate


# =============================================================================
# Convenience: pretty-print results
# =============================================================================

def print_polarizability(atom_name: str, n: int, l: int, j: float,
                         wavelength_nm: float,
                         max_n: int = 550,
                         cache_path: Optional[str] = None,
                         conventional: bool = False):
    """
    Compute and print the polarizability in atomic units.

    Example output:
        Cs 54S_{1/2} at 1064.0 nm  (max_n=550)
        ──────────────────────────────────────────
        Scalar:  -506.12 + 0.03j  a.u.
        Vector:    -9.87 + 0.01j  a.u.
        Tensor:     0.00 + 0.00j  a.u.

    Parameters
    ----------
    conventional : If True, use the conventional resonance term [Eq. 26];
                   if False (default), use the numerically stable form [Eq. 45].
    """
    alpha_s, alpha_v, alpha_t = polarizability(
        atom_name, n, l, j, wavelength_nm,
        max_n=max_n, cache_path=cache_path, conventional=conventional,
    )

    orbitals = {0: 'S', 1: 'P', 2: 'D', 3: 'F'}
    l_str = orbitals.get(l, str(l))
    j_str = f"{int(2*j)}/2"

    s = alpha_s / ATOMIC_UNIT_POL
    v = alpha_v / ATOMIC_UNIT_POL
    t = alpha_t / ATOMIC_UNIT_POL

    cache_str  = "with lifetimes" if cache_path else "real only (no cache)"
    gamma_str  = "conventional γ [Eq. 26]" if conventional else "stable γ [Eq. 45]"

    print(f"{atom_name} {n}{l_str}_{{{j_str}}} at {wavelength_nm} nm  "
          f"(max_n={max_n}, {cache_str}, {gamma_str})")
    print("─" * 50)
    print(f"  Scalar:  {s.real:12.4f} {s.imag:+12.4f}j  a.u.")
    print(f"  Vector:  {v.real:12.4f} {v.imag:+12.4f}j  a.u.")
    print(f"  Tensor:  {t.real:12.4f} {t.imag:+12.4f}j  a.u.")
    print(f"  Ponderomotive: {-e_charge**2 / (m_e * (2*pi*c/(wavelength_nm*1e-9))**2) / ATOMIC_UNIT_POL:.4f} a.u.")


# =============================================================================
# CLI entry point
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute the complex dynamic polarizability of an alkali atom."
    )
    sub = parser.add_subparsers(dest="command")

    # Subcommand: compute
    p_calc = sub.add_parser("compute", help="Compute polarizability at a wavelength")
    p_calc.add_argument("atom", type=str, help="Atom species (e.g. Cs, Rb)")
    p_calc.add_argument("n", type=int, help="Principal quantum number")
    p_calc.add_argument("l", type=int, help="Orbital angular momentum")
    p_calc.add_argument("j", type=float, help="Total angular momentum (e.g. 0.5, 1.5)")
    p_calc.add_argument("wavelength", type=float, help="Wavelength in nm")
    p_calc.add_argument("--max-n", type=int, default=550, help="Max n in sum (default 550)")
    p_calc.add_argument("--cache", type=str, default=None,
                        help="Path to lifetime cache JSON for imaginary polarizability")
    p_calc.add_argument("--conventional", action="store_true", default=False,
                        help="Use the conventional resonance term [Eq. 26] instead "
                             "of the numerically stable form [Eq. 45]")

    # Subcommand: build-cache
    p_cache = sub.add_parser("build-cache", help="Build lifetime cache")
    p_cache.add_argument("atom", type=str, help="Atom species (e.g. Cs, Rb)")
    p_cache.add_argument("--max-n", type=int, default=55, help="Max n (default 55)")
    p_cache.add_argument("--max-l", type=int, default=3, help="Max l (default 3)")
    p_cache.add_argument("--output", type=str, default=None, help="Output JSON path")
    p_cache.add_argument("--force", action="store_true", help="Recompute all states")

    args = parser.parse_args()

    if args.command == "compute":
        print_polarizability(args.atom, args.n, args.l, args.j, args.wavelength,
                             max_n=args.max_n, cache_path=args.cache,
                             conventional=args.conventional)
    elif args.command == "build-cache":
        build_lifetime_cache(args.atom, max_n=args.max_n, max_l=args.max_l,
                             cache_path=args.output, force=args.force)
    else:
        parser.print_help()
