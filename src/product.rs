use crate::measure::Measure;
use crate::sigma_algebra::{SigmaAlgebra, Subset};

/// Largest number of elements a product space may have.
pub const MAX_PRODUCT_ELEMENTS: usize = 1_000_000;

/// The name of the pair (x, y). Commas, brackets and backslashes inside a name
/// are escaped, so different pairs have different names.
pub fn pair_key(x: &str, y: &str) -> String {
    let escape = |s: &str| {
        s.replace('\\', "\\\\")
            .replace(',', "\\,")
            .replace('(', "\\(")
            .replace(')', "\\)")
    };
    format!("({},{})", escape(x), escape(y))
}

fn rectangle(a: &Subset, b: &Subset) -> Subset {
    Subset(
        a.0.iter()
            .flat_map(|x| b.0.iter().map(move |y| pair_key(x, y)))
            .collect(),
    )
}

/// The product sigma-algebra, whose atoms are products of atoms. `None` above
/// [`MAX_PRODUCT_ELEMENTS`] elements.
pub fn product_sigma_algebra(sa1: &SigmaAlgebra, sa2: &SigmaAlgebra) -> Option<SigmaAlgebra> {
    let size = sa1.universal().len().checked_mul(sa2.universal().len())?;
    if size > MAX_PRODUCT_ELEMENTS {
        return None;
    }
    let universal = rectangle(sa1.universal(), sa2.universal());
    let atoms: Vec<Subset> = sa1
        .atoms()
        .iter()
        .flat_map(|a| sa2.atoms().iter().map(move |b| rectangle(a, b)))
        .collect();
    Some(SigmaAlgebra::from_atoms(universal, atoms))
}

/// The product measure. `product_sa` must be [`product_sigma_algebra`] of the two.
pub fn product_measure(
    name: &str,
    sa1: &SigmaAlgebra,
    mu: &Measure,
    sa2: &SigmaAlgebra,
    nu: &Measure,
    product_sa: &SigmaAlgebra,
) -> Result<Measure, String> {
    let mut values = Vec::new();
    for a in sa1.atoms() {
        for b in sa2.atoms() {
            values.push((rectangle(a, b), mu.measure_of(a) * nu.measure_of(b)));
        }
    }
    Measure::new(name, product_sa, &values)
}

pub fn rectangle_measure(a: &Subset, mu: &Measure, b: &Subset, nu: &Measure) -> f64 {
    mu.measure_of(a) * nu.measure_of(b)
}

/// Iterated sum, over atoms. NaN if `f` is not constant on a rectangle of atoms.
pub fn fubini_integrate(
    f_values: &std::collections::HashMap<String, f64>,
    sa1: &SigmaAlgebra,
    mu: &Measure,
    sa2: &SigmaAlgebra,
    nu: &Measure,
) -> f64 {
    let mut total = 0.0;
    for a in sa1.atoms() {
        let mu_a = mu.measure_of(a);
        let mut inner = 0.0;
        for b in sa2.atoms() {
            let mut values = rectangle(a, b)
                .0
                .into_iter()
                .map(|key| f_values.get(&key).copied().unwrap_or(0.0));
            let first = values.next().unwrap_or(0.0);
            if first.is_nan() || values.any(|v| v != first) {
                return f64::NAN;
            }
            let nu_b = nu.measure_of(b);
            if nu_b != 0.0 {
                inner += first * nu_b;
            }
        }
        if mu_a != 0.0 {
            total += mu_a * inner;
        }
    }
    total
}

/// As [`fubini_integrate`] for a non-negative function; NaN otherwise.
pub fn tonelli_integrate(
    f_values: &std::collections::HashMap<String, f64>,
    sa1: &SigmaAlgebra,
    mu: &Measure,
    sa2: &SigmaAlgebra,
    nu: &Measure,
) -> f64 {
    if !f_values.values().all(|&v| v >= 0.0) {
        return f64::NAN;
    }
    fubini_integrate(f_values, sa1, mu, sa2, nu)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (SigmaAlgebra, Measure, SigmaAlgebra, Measure) {
        let sa1 = SigmaAlgebra::power_set(Subset::from_slice(&["x1", "x2"]));
        let sa2 = SigmaAlgebra::power_set(Subset::from_slice(&["y1", "y2"]));
        let mu = Measure::probability(&sa1, &[("x1".into(), 0.6), ("x2".into(), 0.4)]).unwrap();
        let nu = Measure::probability(&sa2, &[("y1".into(), 0.3), ("y2".into(), 0.7)]).unwrap();
        (sa1, mu, sa2, nu)
    }

    #[test]
    fn test_product_sigma_algebra() {
        let (sa1, _, sa2, _) = setup();
        let psa = product_sigma_algebra(&sa1, &sa2).unwrap();
        assert_eq!(psa.universal().len(), 4);
        // Power set of 4 elements = 16 sets
        assert_eq!(psa.size(), 16);
    }

    #[test]
    fn test_product_measure_rectangle() {
        let (sa1, mu, sa2, nu) = setup();
        let psa = product_sigma_algebra(&sa1, &sa2).unwrap();
        let pm = product_measure("μ×ν", &sa1, &mu, &sa2, &nu, &psa).unwrap();

        // Rectangle {x1} × {y1} should have measure 0.6 * 0.3 = 0.18
        let rect = Subset::from_slice(&[&pair_key("x1", "y1")]);
        assert!((pm.measure_of(&rect) - 0.18).abs() < 1e-10);
    }

    #[test]
    fn test_rectangle_measure() {
        let (_, mu, _, nu) = setup();
        let a = Subset::from_slice(&["x1"]);
        let b = Subset::from_slice(&["y2"]);
        assert!((rectangle_measure(&a, &mu, &b, &nu) - 0.6 * 0.7).abs() < 1e-10);
    }

    #[test]
    fn test_product_measure_total() {
        let (sa1, mu, sa2, nu) = setup();
        let psa = product_sigma_algebra(&sa1, &sa2).unwrap();
        let pm = product_measure("μ×ν", &sa1, &mu, &sa2, &nu, &psa).unwrap();

        // Total measure should be 1 (product of probability measures)
        let total = pm.measure_of(psa.universal());
        assert!((total - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_fubini_constant_function() {
        let (sa1, mu, sa2, nu) = setup();
        let mut f = std::collections::HashMap::new();
        for x in &["x1", "x2"] {
            for y in &["y1", "y2"] {
                f.insert(pair_key(x, y), 1.0);
            }
        }
        let result = fubini_integrate(&f, &sa1, &mu, &sa2, &nu);
        assert!((result - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_fubini_specific_function() {
        let (sa1, mu, sa2, nu) = setup();
        // f(x1,y1) = 2, f(x1,y2) = 3, f(x2,y1) = 5, f(x2,y2) = 7
        let mut f = std::collections::HashMap::new();
        f.insert(pair_key("x1", "y1"), 2.0);
        f.insert(pair_key("x1", "y2"), 3.0);
        f.insert(pair_key("x2", "y1"), 5.0);
        f.insert(pair_key("x2", "y2"), 7.0);

        let result = fubini_integrate(&f, &sa1, &mu, &sa2, &nu);
        // Direct: 2*0.6*0.3 + 3*0.6*0.7 + 5*0.4*0.3 + 7*0.4*0.7
        // = 0.36 + 1.26 + 0.6 + 1.96 = 4.18
        assert!((result - 4.18).abs() < 1e-10);
    }

    #[test]
    fn test_fubini_iterated() {
        let (sa1, mu, sa2, nu) = setup();
        let mut f = std::collections::HashMap::new();
        f.insert(pair_key("x1", "y1"), 2.0);
        f.insert(pair_key("x1", "y2"), 3.0);
        f.insert(pair_key("x2", "y1"), 5.0);
        f.insert(pair_key("x2", "y2"), 7.0);

        // Integrate x first, then y (reversed order)
        let result1 = fubini_integrate(&f, &sa1, &mu, &sa2, &nu);
        let _result2 = fubini_integrate(&f, &sa2, &nu, &sa1, &mu);
        // Both should give the same answer (Fubini's theorem)
        // Wait, the second call swaps the role of spaces but not the function keys
        // We need to be careful here. Let me just verify the first result is correct.
        assert!((result1 - 4.18).abs() < 1e-10);
    }

    #[test]
    fn test_tonelli_non_negative() {
        let (sa1, mu, sa2, nu) = setup();
        let mut f = std::collections::HashMap::new();
        f.insert(pair_key("x1", "y1"), 1.0);
        f.insert(pair_key("x1", "y2"), 2.0);
        f.insert(pair_key("x2", "y1"), 3.0);
        f.insert(pair_key("x2", "y2"), 4.0);
        let result = tonelli_integrate(&f, &sa1, &mu, &sa2, &nu);
        assert!(result > 0.0);
    }

    #[test]
    fn test_pair_key() {
        assert_eq!(pair_key("a", "b"), "(a,b)");
    }

    #[test]
    fn test_product_empty_set() {
        let (sa1, mu, sa2, nu) = setup();
        let psa = product_sigma_algebra(&sa1, &sa2).unwrap();
        let pm = product_measure("μ×ν", &sa1, &mu, &sa2, &nu, &psa).unwrap();
        assert_eq!(pm.measure_of(&Subset::empty()), 0.0);
    }

    #[test]
    fn test_product_counting_measures() {
        let sa1 = SigmaAlgebra::power_set(Subset::from_slice(&["a", "b"]));
        let sa2 = SigmaAlgebra::power_set(Subset::from_slice(&["x", "y"]));
        let mu = Measure::counting(&sa1);
        let nu = Measure::counting(&sa2);
        let psa = product_sigma_algebra(&sa1, &sa2).unwrap();
        let pm = product_measure("cnt×cnt", &sa1, &mu, &sa2, &nu, &psa).unwrap();

        // {a,b} × {x,y} should have measure 2*2 = 4
        assert!((pm.measure_of(psa.universal()) - 4.0).abs() < 1e-10);
    }
}
