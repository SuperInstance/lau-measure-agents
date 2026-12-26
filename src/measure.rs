use crate::sigma_algebra::{is_union_of, SigmaAlgebra, Subset};
use serde::{Deserialize, Serialize};

type Atoms = Vec<(Subset, f64)>;

/// Sum over the atoms inside `s`; NaN if `s` is not a union of atoms.
fn sum_over(atoms: &Atoms, s: &Subset) -> f64 {
    if !is_union_of(s, atoms.iter().map(|(a, _)| a)) {
        return f64::NAN;
    }
    atoms
        .iter()
        .filter(|(a, _)| a.is_subset_of(s))
        .map(|(_, w)| w)
        .fold(0.0, |x, y| x + y)
}

fn same_atoms(a: &Atoms, b: &Atoms) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.0 == y.0)
}

/// A finite non-negative measure on a finite sigma-algebra.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Measure {
    name: String,
    atoms: Atoms,
}

impl Measure {
    fn from_fn(name: String, algebra: &SigmaAlgebra, f: impl Fn(&Subset) -> f64) -> Self {
        let atoms = algebra.atoms().iter().map(|a| (a.clone(), f(a))).collect();
        Measure { name, atoms }
    }

    /// `values` gives the measure of chosen sets. Atoms not listed get 0, and
    /// every listed set must then equal the sum of its atoms.
    pub fn new(
        name: &str,
        algebra: &SigmaAlgebra,
        values: &[(Subset, f64)],
    ) -> Result<Self, String> {
        for (s, v) in values {
            if !v.is_finite() || *v < 0.0 {
                return Err(format!(
                    "Measure must be finite and non-negative, got {}",
                    v
                ));
            }
            if !algebra.is_measurable(s) {
                return Err("Cannot assign measure to non-measurable set".to_string());
            }
        }
        let mu = Self::from_fn(name.to_string(), algebra, |a| {
            values.iter().find(|(s, _)| s == a).map_or(0.0, |(_, v)| *v)
        });
        for (s, v) in values {
            let sum = mu.measure_of(s);
            if (sum - v).abs() > 1e-9 * v.max(1.0) {
                return Err(format!(
                    "Not additive: {:?} was given {} but its atoms sum to {}",
                    s.0, v, sum
                ));
            }
        }
        Ok(mu)
    }

    pub fn counting(algebra: &SigmaAlgebra) -> Self {
        Self::from_fn("counting".to_string(), algebra, |a| a.len() as f64)
    }

    pub fn dirac(algebra: &SigmaAlgebra, point: &str) -> Result<Self, String> {
        if !algebra.universal().contains(point) {
            return Err(format!("'{}' is not in the space", point));
        }
        Ok(Self::from_fn(format!("dirac_{}", point), algebra, |a| {
            f64::from(a.contains(point))
        }))
    }

    pub fn probability(algebra: &SigmaAlgebra, weights: &[(String, f64)]) -> Result<Self, String> {
        let mut map = std::collections::HashMap::new();
        for (e, w) in weights {
            if !w.is_finite() || *w < 0.0 {
                return Err(format!("Weight of '{}' must be finite and non-negative", e));
            }
            if !algebra.universal().contains(e) {
                return Err(format!("'{}' is not in the space", e));
            }
            if map.insert(e.as_str(), *w).is_some() {
                return Err(format!("'{}' is listed twice", e));
            }
        }
        let total: f64 = weights.iter().map(|(_, w)| w).sum();
        if (total - 1.0).abs() > 1e-10 {
            return Err(format!("Weights must sum to 1, got {}", total));
        }
        Ok(Self::from_fn("probability".to_string(), algebra, |a| {
            a.0.iter().filter_map(|e| map.get(e.as_str())).sum()
        }))
    }

    pub fn uniform(algebra: &SigmaAlgebra) -> Result<Self, String> {
        let n = algebra.universal().len() as f64;
        if n == 0.0 {
            return Err("Cannot create uniform measure on empty space".to_string());
        }
        Ok(Self::from_fn("probability".to_string(), algebra, |a| {
            a.len() as f64 / n
        }))
    }

    /// The measure of `s`, or NaN if `s` is not measurable.
    pub fn measure_of(&self, s: &Subset) -> f64 {
        sum_over(&self.atoms, s)
    }

    /// Each atom of the sigma-algebra with its measure.
    pub fn atoms(&self) -> &[(Subset, f64)] {
        &self.atoms
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn total_mass(&self) -> f64 {
        self.atoms.iter().map(|(_, w)| w).fold(0.0, |x, y| x + y)
    }

    pub fn is_probability(&self) -> bool {
        (self.total_mass() - 1.0).abs() < 1e-10
    }

    pub fn is_finite(&self) -> bool {
        self.total_mass().is_finite()
    }

    /// False also when the two measures live on different sigma-algebras.
    pub fn is_absolutely_continuous_wrt(&self, other: &Measure) -> bool {
        same_atoms(&self.atoms, &other.atoms)
            && self
                .atoms
                .iter()
                .zip(&other.atoms)
                .all(|(a, b)| a.1 == 0.0 || b.1 > 0.0)
    }

    /// False also when the two measures live on different sigma-algebras.
    pub fn is_singular_with(&self, other: &Measure) -> bool {
        same_atoms(&self.atoms, &other.atoms)
            && self
                .atoms
                .iter()
                .zip(&other.atoms)
                .all(|(a, b)| a.1 == 0.0 || b.1 == 0.0)
    }

    fn checked(name: String, atoms: Atoms) -> Option<Measure> {
        atoms
            .iter()
            .all(|(_, w)| w.is_finite() && *w >= 0.0)
            .then_some(Measure { name, atoms })
    }

    fn combine(&self, other: &Measure, name: String, f: fn(f64, f64) -> f64) -> Option<Measure> {
        if !same_atoms(&self.atoms, &other.atoms) {
            return None;
        }
        let atoms = self
            .atoms
            .iter()
            .zip(&other.atoms)
            .map(|(a, b)| (a.0.clone(), f(a.1, b.1)))
            .collect();
        Self::checked(name, atoms)
    }

    /// `None` if the result is not a finite measure.
    pub fn scale(&self, c: f64) -> Option<Measure> {
        let atoms = self.atoms.iter().map(|(a, w)| (a.clone(), w * c)).collect();
        Self::checked(format!("{}*{}", c, self.name), atoms)
    }

    pub fn add(&self, other: &Measure) -> Option<Measure> {
        let name = format!("{}+{}", self.name, other.name);
        self.combine(other, name, |a, b| a + b)
    }

    /// `None` if `other` is larger than `self` on some atom.
    pub fn subtract(&self, other: &Measure) -> Option<Measure> {
        let name = format!("{}-{}", self.name, other.name);
        self.combine(other, name, |a, b| a - b)
    }
}

/// A signed measure given by its values on disjoint pieces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedMeasure {
    name: String,
    atoms: Atoms,
}

impl SignedMeasure {
    pub fn new(name: &str, values: &[(Subset, f64)]) -> Result<Self, String> {
        let mut seen = std::collections::BTreeSet::new();
        let mut atoms = Vec::new();
        for (s, v) in values {
            if !v.is_finite() || (s.is_empty() && *v != 0.0) {
                return Err(format!("Value {} is not allowed", v));
            }
            if !s.0.iter().all(|e| seen.insert(e.clone())) {
                return Err("Pieces of a signed measure must be disjoint".to_string());
            }
            if !s.is_empty() {
                atoms.push((s.clone(), *v));
            }
        }
        atoms.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(SignedMeasure {
            name: name.to_string(),
            atoms,
        })
    }

    /// Elements outside every piece carry nothing. NaN if `s` cuts a piece.
    pub fn measure_of(&self, s: &Subset) -> f64 {
        let known = self
            .atoms
            .iter()
            .fold(Subset::empty(), |u, a| u.union(&a.0));
        sum_over(&self.atoms, &s.intersection(&known))
    }

    pub fn total_variation(&self) -> f64 {
        self.atoms
            .iter()
            .map(|(_, v)| v.abs())
            .fold(0.0, |x, y| x + y)
    }

    pub fn jordan_decomposition(&self) -> (Measure, Measure) {
        let part = |suffix: &str, sign: f64| Measure {
            name: format!("{}_{}", self.name, suffix),
            atoms: self
                .atoms
                .iter()
                .map(|(a, v)| (a.clone(), (sign * v).max(0.0)))
                .collect(),
        };
        (part("pos", 1.0), part("neg", -1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sigma_algebra::SigmaAlgebra;

    fn make_power_set() -> SigmaAlgebra {
        SigmaAlgebra::power_set(Subset::from_slice(&["a", "b", "c"]))
    }

    #[test]
    fn test_counting_measure() {
        let sa = make_power_set();
        let mu = Measure::counting(&sa);
        assert_eq!(mu.measure_of(&Subset::empty()), 0.0);
        assert_eq!(mu.measure_of(&Subset::from_slice(&["a"])), 1.0);
        assert_eq!(mu.measure_of(&Subset::from_slice(&["a", "b"])), 2.0);
        assert_eq!(mu.measure_of(&Subset::from_slice(&["a", "b", "c"])), 3.0);
    }

    #[test]
    fn test_dirac_measure() {
        let sa = make_power_set();
        let mu = Measure::dirac(&sa, "a").unwrap();
        assert_eq!(mu.measure_of(&Subset::from_slice(&["a"])), 1.0);
        assert_eq!(mu.measure_of(&Subset::from_slice(&["b"])), 0.0);
        assert_eq!(mu.measure_of(&Subset::from_slice(&["a", "b"])), 1.0);
    }

    #[test]
    fn test_probability_measure() {
        let sa = make_power_set();
        let mu = Measure::probability(
            &sa,
            &[
                ("a".to_string(), 0.5),
                ("b".to_string(), 0.3),
                ("c".to_string(), 0.2),
            ],
        )
        .unwrap();
        assert!(mu.is_probability());
        assert_eq!(mu.measure_of(&Subset::from_slice(&["a", "b"])), 0.8);
    }

    #[test]
    fn test_uniform_measure() {
        let sa = make_power_set();
        let mu = Measure::uniform(&sa).unwrap();
        assert!(mu.is_probability());
        assert!((mu.measure_of(&Subset::from_slice(&["a"])) - 1.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_negative_measure_rejected() {
        let sa = make_power_set();
        let result = Measure::new("bad", &sa, &[(Subset::from_slice(&["a"]), -1.0)]);
        assert!(result.is_err());
    }

    #[test]
    fn test_scale_measure() {
        let sa = make_power_set();
        let mu = Measure::counting(&sa);
        let scaled = mu.scale(2.0).unwrap();
        assert_eq!(scaled.measure_of(&Subset::from_slice(&["a"])), 2.0);
        assert_eq!(scaled.measure_of(&Subset::from_slice(&["a", "b"])), 4.0);
    }

    #[test]
    fn test_add_measures() {
        let sa = make_power_set();
        let mu1 = Measure::dirac(&sa, "a").unwrap();
        let mu2 = Measure::dirac(&sa, "b").unwrap();
        let sum = mu1.add(&mu2).unwrap();
        assert_eq!(sum.measure_of(&Subset::from_slice(&["a"])), 1.0);
        assert_eq!(sum.measure_of(&Subset::from_slice(&["b"])), 1.0);
        assert_eq!(sum.measure_of(&Subset::from_slice(&["a", "b"])), 2.0);
    }

    #[test]
    fn test_absolute_continuity() {
        let sa = make_power_set();
        let mu = Measure::counting(&sa);
        let nu = Measure::uniform(&sa).unwrap();
        assert!(nu.is_absolutely_continuous_wrt(&mu));
        // Counting is not a.c. w.r.t. uniform? Actually counting is a.c. w.r.t. uniform
        // since uniform is positive on all non-empty sets. So both directions hold.
        assert!(mu.is_absolutely_continuous_wrt(&nu));
    }

    #[test]
    fn test_not_absolutely_continuous() {
        let sa = make_power_set();
        let mu = Measure::dirac(&sa, "a").unwrap();
        let nu = Measure::dirac(&sa, "b").unwrap();
        // nu({b}) > 0 but mu({b}) = 0, so nu is not a.c. w.r.t. mu
        assert!(!nu.is_absolutely_continuous_wrt(&mu));
    }

    #[test]
    fn test_signed_measure() {
        let sm = SignedMeasure::new(
            "test",
            &[
                (Subset::from_slice(&["a"]), 2.0),
                (Subset::from_slice(&["b"]), -1.0),
            ],
        )
        .unwrap();
        assert_eq!(sm.measure_of(&Subset::from_slice(&["a"])), 2.0);
        assert_eq!(sm.measure_of(&Subset::from_slice(&["b"])), -1.0);
    }

    #[test]
    fn test_jordan_decomposition() {
        let sm = SignedMeasure::new(
            "test",
            &[
                (Subset::from_slice(&["a"]), 3.0),
                (Subset::from_slice(&["b"]), -2.0),
            ],
        )
        .unwrap();
        let (pos, neg) = sm.jordan_decomposition();
        assert_eq!(pos.measure_of(&Subset::from_slice(&["a"])), 3.0);
        assert_eq!(pos.measure_of(&Subset::from_slice(&["b"])), 0.0);
        assert_eq!(neg.measure_of(&Subset::from_slice(&["a"])), 0.0);
        assert_eq!(neg.measure_of(&Subset::from_slice(&["b"])), 2.0);
    }

    #[test]
    fn test_measure_name() {
        let sa = make_power_set();
        let mu = Measure::counting(&sa);
        assert_eq!(mu.name(), "counting");
    }

    #[test]
    fn test_is_finite() {
        let sa = make_power_set();
        let mu = Measure::counting(&sa);
        assert!(mu.is_finite());
    }

    #[test]
    fn test_subtract_measures() {
        let sa = make_power_set();
        let mu1 = Measure::counting(&sa);
        let mu2 = Measure::dirac(&sa, "a").unwrap();
        let diff = mu1.subtract(&mu2).unwrap();
        assert_eq!(diff.measure_of(&Subset::from_slice(&["a"])), 0.0);
        assert_eq!(diff.measure_of(&Subset::from_slice(&["b"])), 1.0);
    }
}
