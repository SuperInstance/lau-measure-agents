# Changelog

## 0.2.0

The crate is now described as what it is: measure theory on finite sets.

### Fixed
- `measure_of` returned 0 for sets that were not listed; it now adds up atoms.
  This also affected total mass, decompositions, pushforwards and Riesz.
- Integrals over a coarse sigma-algebra were 0.
- Point masses at different points were not reported singular.
- Total variation was half the right value.
- Negative, NaN or foreign-element probability weights were accepted.
- Power sets listed every subset and ran out of memory or overflowed.
- Overlapping intervals were counted twice.
- A state with no observation matched the observation "".
- `pair_key` gave the same name to different pairs when names held commas.
- `verify` functions passed with no test sets or with NaN.

### Changed
- A sigma-algebra is stored as its atoms. Saved data from 0.1.0 does not load.
- `measure_of` is NaN for a set that is not measurable.
- `measurable_sets`, `scale`, `add`, `subtract`, `product_sigma_algebra`,
  `monotone_convergence`, `dominated_convergence`, `LebesgueDecomposition::compute`
  and `HahnDecomposition::compute` return `Option`.
- `SignedMeasure::new`, `product_measure`, `pushforward` and `pullback` return `Result`.
- `LebesgueDecomposition::compute` takes only the two measures.
