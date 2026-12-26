//! Lebesgue decomposition: ν = ν_ac + ν_singular
//!
//! Any σ-finite measure ν can be uniquely decomposed as:
//! - ν_ac: absolutely continuous part (ν_ac ≪ μ)
//! - ν_s: singular part (ν_s ⊥ μ)
//!
//! where ν_ac and ν_s are mutually singular.

use crate::measure::Measure;
use crate::sigma_algebra::{SigmaAlgebra, Subset};
use serde::{Deserialize, Serialize};

/// Lebesgue decomposition of a measure relative to a reference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LebesgueDecomposition {
    /// Absolutely continuous part: ν_ac ≪ μ.
    pub ac_part: Measure,
    /// Singular part: ν_s ⊥ μ.
    pub singular_part: Measure,
    /// The original measure ν.
    pub original_name: String,
    /// The reference measure μ.
    pub reference_name: String,
}

impl LebesgueDecomposition {
    /// Compute the Lebesgue decomposition of ν with respect to μ.
    ///
    /// For finite spaces:
    /// - ac_part: contributions where μ > 0 (ν_ac({x}) = ν({x}) if μ({x}) > 0)
    /// - singular_part: contributions where μ = 0
    ///
    /// `None` if the two measures use different sigma-algebras.
    pub fn compute(nu: &Measure, mu: &Measure) -> Option<Self> {
        let atoms = |m: &Measure| m.atoms().iter().map(|(a, _)| a.clone()).collect::<Vec<_>>();
        if atoms(nu) != atoms(mu) {
            return None;
        }
        let universal = atoms(nu).iter().fold(Subset::empty(), |u, a| u.union(a));
        let algebra = SigmaAlgebra::from_atoms(universal, atoms(nu));
        // The part of ν on the atoms where μ has mass, or has none.
        let part = |on_support: bool, suffix: &str| {
            let values: Vec<_> = mu
                .atoms()
                .iter()
                .filter(|(_, m)| (*m > 0.0) == on_support)
                .map(|(a, _)| (a.clone(), nu.measure_of(a)))
                .collect();
            Measure::new(&format!("{}_{}", nu.name(), suffix), &algebra, &values).ok()
        };

        Some(LebesgueDecomposition {
            ac_part: part(true, "ac")?,
            singular_part: part(false, "sing")?,
            original_name: nu.name().to_string(),
            reference_name: mu.name().to_string(),
        })
    }

    pub fn verify(&self, nu: &Measure, elements: &[String]) -> bool {
        if elements.is_empty() {
            return false;
        }
        for elem in elements {
            let singleton = Subset::from_slice(&[elem]);
            let nu_val = nu.measure_of(&singleton);
            let ac_val = self.ac_part.measure_of(&singleton);
            let sing_val = self.singular_part.measure_of(&singleton);
            if !matches!((nu_val - ac_val - sing_val).abs(), e if e <= 1e-10) {
                return false;
            }
        }
        true
    }

    /// Is the decomposition pure (entirely ac or entirely singular)?
    pub fn is_pure(&self) -> PureType {
        let ac_has_mass = self.ac_part.total_mass() > 1e-10;
        let sing_has_mass = self.singular_part.total_mass() > 1e-10;
        match (ac_has_mass, sing_has_mass) {
            (true, false) => PureType::AbsolutelyContinuous,
            (false, true) => PureType::Singular,
            (true, true) => PureType::Mixed,
            (false, false) => PureType::Zero,
        }
    }
}

/// Classification of decomposition purity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PureType {
    /// Entirely absolutely continuous w.r.t. μ.
    AbsolutelyContinuous,
    /// Entirely singular w.r.t. μ.
    Singular,
    /// Both components present.
    Mixed,
    /// Zero measure.
    Zero,
}

/// Hahn decomposition: for a signed measure μ, partition Ω = P ∪ N
/// where μ is non-negative on P and non-positive on N.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HahnDecomposition {
    /// Positive set.
    pub positive: Subset,
    /// Negative set.
    pub negative: Subset,
}

impl HahnDecomposition {
    /// Compute the Hahn decomposition for a signed measure on a finite space.
    /// `None` if a value is NaN or an element is listed twice.
    pub fn compute(values: &[(String, f64)]) -> Option<Self> {
        let mut seen = std::collections::HashSet::new();
        if values.iter().any(|(e, v)| v.is_nan() || !seen.insert(e)) {
            return None;
        }
        let mut pos = std::collections::BTreeSet::new();
        let mut neg = std::collections::BTreeSet::new();

        for (elem, val) in values {
            if *val >= 0.0 {
                pos.insert(elem.clone());
            } else {
                neg.insert(elem.clone());
            }
        }

        Some(HahnDecomposition {
            positive: Subset(pos),
            negative: Subset(neg),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup_decomp() -> (SigmaAlgebra, Measure, Measure) {
        let sa = SigmaAlgebra::power_set(Subset::from_slice(&["a", "b", "c", "d"]));
        // μ is positive on {a, b}, zero on {c, d}
        let mu = Measure::new(
            "mu",
            &sa,
            &[
                (Subset::from_slice(&["a"]), 0.3),
                (Subset::from_slice(&["b"]), 0.2),
                (Subset::from_slice(&["c"]), 0.0),
                (Subset::from_slice(&["d"]), 0.0),
            ],
        )
        .unwrap();
        // ν has mass everywhere
        let nu = Measure::new(
            "nu",
            &sa,
            &[
                (Subset::from_slice(&["a"]), 0.4),
                (Subset::from_slice(&["b"]), 0.3),
                (Subset::from_slice(&["c"]), 0.2),
                (Subset::from_slice(&["d"]), 0.1),
            ],
        )
        .unwrap();
        (sa, mu, nu)
    }

    #[test]
    fn test_lebesgue_decomposition() {
        let (_, mu, nu) = setup_decomp();
        let decomp = LebesgueDecomposition::compute(&nu, &mu).unwrap();

        // ac part: {a} → 0.4, {b} → 0.3 (where μ > 0)
        assert!((decomp.ac_part.measure_of(&Subset::from_slice(&["a"])) - 0.4).abs() < 1e-10);
        assert!((decomp.ac_part.measure_of(&Subset::from_slice(&["b"])) - 0.3).abs() < 1e-10);

        // singular part: {c} → 0.2, {d} → 0.1 (where μ = 0)
        assert!((decomp.singular_part.measure_of(&Subset::from_slice(&["c"])) - 0.2).abs() < 1e-10);
        assert!((decomp.singular_part.measure_of(&Subset::from_slice(&["d"])) - 0.1).abs() < 1e-10);
    }

    #[test]
    fn test_decomposition_verify() {
        let (_, mu, nu) = setup_decomp();
        let elems: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];
        let decomp = LebesgueDecomposition::compute(&nu, &mu).unwrap();
        assert!(decomp.verify(&nu, &elems));
    }

    #[test]
    fn test_pure_ac() {
        let sa = SigmaAlgebra::power_set(Subset::from_slice(&["a", "b"]));
        let mu = Measure::uniform(&sa).unwrap();
        let nu = Measure::probability(&sa, &[("a".into(), 0.6), ("b".into(), 0.4)]).unwrap();
        let decomp = LebesgueDecomposition::compute(&nu, &mu).unwrap();
        assert_eq!(decomp.is_pure(), PureType::AbsolutelyContinuous);
    }

    #[test]
    fn test_pure_singular() {
        let sa = SigmaAlgebra::power_set(Subset::from_slice(&["a", "b"]));
        let mu = Measure::dirac(&sa, "a").unwrap();
        let nu = Measure::dirac(&sa, "b").unwrap();
        let decomp = LebesgueDecomposition::compute(&nu, &mu).unwrap();
        assert_eq!(decomp.is_pure(), PureType::Singular);
    }

    #[test]
    fn test_mixed_decomposition() {
        let (_, mu, nu) = setup_decomp();
        let decomp = LebesgueDecomposition::compute(&nu, &mu).unwrap();
        assert_eq!(decomp.is_pure(), PureType::Mixed);
    }

    #[test]
    fn test_hahn_decomposition() {
        let values = vec![
            ("a".into(), 2.0),
            ("b".into(), -1.0),
            ("c".into(), 0.5),
            ("d".into(), -3.0),
        ];
        let hahn = HahnDecomposition::compute(&values).unwrap();
        assert!(hahn.positive.contains("a"));
        assert!(hahn.positive.contains("c"));
        assert!(hahn.negative.contains("b"));
        assert!(hahn.negative.contains("d"));
    }

    #[test]
    fn test_hahn_all_positive() {
        let values = vec![("a".into(), 1.0), ("b".into(), 2.0)];
        let hahn = HahnDecomposition::compute(&values).unwrap();
        assert!(hahn.negative.is_empty());
    }

    #[test]
    fn test_hahn_all_negative() {
        let values = vec![("a".into(), -1.0), ("b".into(), -2.0)];
        let hahn = HahnDecomposition::compute(&values).unwrap();
        assert!(hahn.positive.is_empty());
    }

    #[test]
    fn test_decomposition_same_measure() {
        let sa = SigmaAlgebra::power_set(Subset::from_slice(&["a", "b"]));
        let mu = Measure::uniform(&sa).unwrap();
        let decomp = LebesgueDecomposition::compute(&mu, &mu).unwrap();
        assert_eq!(decomp.is_pure(), PureType::AbsolutelyContinuous);
    }

    #[test]
    fn test_decomposition_zero_reference() {
        let sa = SigmaAlgebra::power_set(Subset::from_slice(&["a"]));
        let mu = Measure::new("zero", &sa, &[]).unwrap();
        let nu = Measure::dirac(&sa, "a").unwrap();
        let decomp = LebesgueDecomposition::compute(&nu, &mu).unwrap();
        assert_eq!(decomp.is_pure(), PureType::Singular);
    }
}
