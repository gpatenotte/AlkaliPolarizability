# Absence of Far-Detuned Attractive Optical Traps for Alkali Rydberg Atoms

Code accompanying:

> G. E. Patenotte, Y. Kim, S. Gebretsadkan, and K.-K. Ni,
> "Absence of Far-Detuned Attractive Optical Traps for Alkali Rydberg Atoms" (2026).
> [arXiv:2603.24789](https://arxiv.org/abs/2603.24789)

## Overview

`polarizability_paper.py` computes the complex dynamic polarizability of an alkali
atom fine-structure level |nLSJ⟩ decomposed into scalar (α_s), vector (α_v), and
tensor (α_t) components via the sum-over-states expression (Eq. 24 of the paper).

The key feature is the numerically stable "insensitive" resonance term (Eq. 45),
which subtracts the analytically zero ω⁻¹ (vector) and ω⁻² (tensor) contributions
from the conventional sum. This eliminates catastrophic cancellation and reveals that
α_v ~ ω⁻³ and α_t ~ ω⁻⁴ for far-detuned fields — negligibly small compared to the
ponderomotive α_s ~ ω⁻², contrary to prior predictions.

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.8+.

## Usage

### As a library

```python
from polarizability_paper import polarizability, polarizability_array, ATOMIC_UNIT_POL

# Scalar, vector, and tensor polarizability of Cs 54S_{1/2} at 1064 nm
alpha_s, alpha_v, alpha_t = polarizability("Cs", n=54, l=0, j=0.5, wavelength_nm=1064.0)

# Convert from SI to atomic units
print(alpha_s / ATOMIC_UNIT_POL)   # ≈ -541 + 0j  a.u.
print(alpha_v / ATOMIC_UNIT_POL)   # ≈ +1.7 + 0j  a.u.  (negligible)

# Sweep over wavelengths (vectorized — fast)
import numpy as np
wls = np.linspace(800, 1200, 500)
alpha_s, alpha_v, alpha_t = polarizability_array("Cs", n=54, l=0, j=0.5, wavelengths_nm=wls)
```

### With imaginary part (scattering rates)

Build a lifetime cache once, then pass it to any computation:

```bash
# Build cache (takes a few minutes; results are stored persistently by ARC)
python polarizability_paper.py build-cache Cs --max-n 55 --output Cs_lifetime_cache.json
```

```python
alpha_s, alpha_v, alpha_t = polarizability(
    "Cs", n=54, l=0, j=0.5, wavelength_nm=1064.0,
    cache_path="Cs_lifetime_cache.json"
)
# alpha_s.imag encodes the photon scattering rate
```

### As a command-line tool

```bash
# Print polarizability at a single wavelength (real part only)
python polarizability_paper.py compute Cs 54 0 0.5 1064.0

# With lifetime cache for imaginary part
python polarizability_paper.py compute Cs 54 0 0.5 1064.0 --cache Cs_lifetime_cache.json
```

## Supported atoms

Cs, Rb, Rb85, K, K39, K40, Na, Li6, Li7 — any species supported by
[ARC (Alkali Rydberg Calculator)](https://github.com/nikolasibalic/ARC-Alkali-Rydberg-Calculator).

## Notes on the lifetime cache

The lifetime cache JSON file (~6 MB for Cs with max_n=55) is not included in this
repository due to size. It can be regenerated with the `build-cache` command above.
ARC also maintains its own persistent SQLite cache of radial matrix elements at
`~/.arc-data/`, so repeated computations for the same states are fast.

## Acknowledgements

Original code written by Gabriel E. Patenotte.
Refactored and edited with assistance from Anthropic Claude (claude.ai).

This work was supported by the NSF, AFOSR, and the Harvard-MIT Center for Ultracold Atoms.

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use this code, please cite the paper above. A machine-readable citation is
provided in [CITATION.cff](CITATION.cff).
