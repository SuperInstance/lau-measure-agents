//! Pushforward measure: measure induced by a measurable map.
//!
//! Given a measurable map T: (Ω, 𝔉, μ) → (Ω', 𝔊),
//! the pushforward measure T*μ on Ω' is defined by:
//! (T*μ)(B) = μ(T⁻¹(B)) for all B ∈ 𝔊.

use crate::measurable_function::MeasurableFunction;
use crate::measure::Measure;
use crate::sigma_algebra::{SigmaAlgebra, Subset};

/// The image measure B -> mu(f^-1(B)). Fails if a preimage is not measurable
/// or some mass of `mu` has no image in the codomain.
pub fn pushforward(
    name: &str,
    f: &MeasurableFunction,
    mu: &Measure,
    domain_algebra: &SigmaAlgebra,
    codomain_algebra: &SigmaAlgebra,
) -> Result<Measure, String> {
    let mut values = Vec::new();
    for b in codomain_algebra.atoms() {
        let preimage = f.preimage(b).intersection(domain_algebra.universal());
        values.push((b.clone(), mu.measure_of(&preimage)));
    }
    let pushed = Measure::new(name, codomain_algebra, &values)?;
    let (before, after) = (mu.total_mass(), pushed.total_mass());
    if (before - after).abs() > 1e-9 * before.max(1.0) {
        return Err(format!(
            "Mass {} of {} has no image",
            before - after,
            before
        ));
    }
    Ok(pushed)
}

pub fn pushforward_probability(
    name: &str,
    f: &MeasurableFunction,
    mu: &Measure,
    domain_algebra: &SigmaAlgebra,
    codomain_algebra: &SigmaAlgebra,
) -> Result<Measure, String> {
    if !mu.is_probability() {
        return Err("The measure to push forward is not a probability".to_string());
    }
    pushforward(name, f, mu, domain_algebra, codomain_algebra)
}

/// The measure A -> nu(f(A)). This is a measure only when different atoms have
/// disjoint measurable images; otherwise it fails.
pub fn pullback(
    name: &str,
    f: &MeasurableFunction,
    nu: &Measure,
    domain_algebra: &SigmaAlgebra,
    codomain_algebra: &SigmaAlgebra,
) -> Result<Measure, String> {
    let mut seen = Subset::empty();
    let mut values = Vec::new();
    for a in domain_algebra.atoms() {
        let image = f.image(a);
        if !codomain_algebra.is_measurable(&image) || !image.intersection(&seen).is_empty() {
            return Err("Images of atoms must be measurable and disjoint".to_string());
        }
        seen = seen.union(&image);
        values.push((a.clone(), nu.measure_of(&image)));
    }
    Measure::new(name, domain_algebra, &values)
}

/// Change of variables formula:
/// ∫ g d(T*μ) = ∫ (g ∘ T) dμ
pub fn change_of_variables(
    g_values: &std::collections::HashMap<String, f64>,
    f: &MeasurableFunction,
    mu: &Measure,
    domain_elements: &[String],
) -> f64 {
    let mut total = 0.0;
    for elem in domain_elements {
        let singleton = Subset::from_slice(&[elem]);
        let mu_val = mu.measure_of(&singleton);
        let Some(dst) = f.apply(elem) else {
            return f64::NAN;
        };
        total += g_values.get(dst).copied().unwrap_or(0.0) * mu_val;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup_pushforward() -> (SigmaAlgebra, SigmaAlgebra, Measure, MeasurableFunction) {
        let domain = SigmaAlgebra::power_set(Subset::from_slice(&["a", "b", "c"]));
        let codomain = SigmaAlgebra::power_set(Subset::from_slice(&["x", "y"]));
        let mu = Measure::probability(
            &domain,
            &[("a".into(), 0.5), ("b".into(), 0.3), ("c".into(), 0.2)],
        )
        .unwrap();
        let f = MeasurableFunction::new(
            "T",
            &domain,
            &codomain,
            &[
                ("a".into(), "x".into()),
                ("b".into(), "x".into()),
                ("c".into(), "y".into()),
            ],
        )
        .unwrap();
        (domain, codomain, mu, f)
    }

    #[test]
    fn test_pushforward_basic() {
        let (domain, codomain, mu, f) = setup_pushforward();
        let pf = pushforward("T*μ", &f, &mu, &domain, &codomain).unwrap();
        // T*μ({x}) = μ({a,b}) = 0.8
        assert!((pf.measure_of(&Subset::from_slice(&["x"])) - 0.8).abs() < 1e-10);
        // T*μ({y}) = μ({c}) = 0.2
        assert!((pf.measure_of(&Subset::from_slice(&["y"])) - 0.2).abs() < 1e-10);
    }

    #[test]
    fn test_pushforward_total() {
        let (domain, codomain, mu, f) = setup_pushforward();
        let pf = pushforward("T*μ", &f, &mu, &domain, &codomain).unwrap();
        // Total should be 1 (probability measure)
        let total = pf.measure_of(codomain.universal());
        assert!((total - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_pushforward_empty() {
        let (domain, codomain, mu, f) = setup_pushforward();
        let pf = pushforward("T*μ", &f, &mu, &domain, &codomain).unwrap();
        assert_eq!(pf.measure_of(&Subset::empty()), 0.0);
    }

    #[test]
    fn test_change_of_variables() {
        let (_, _, mu, f) = setup_pushforward();
        let g = std::collections::HashMap::from([("x".into(), 3.0), ("y".into(), 5.0)]);
        let elems = vec!["a".into(), "b".into(), "c".into()];
        let result = change_of_variables(&g, &f, &mu, &elems);
        // g(T(a))*μ(a) + g(T(b))*μ(b) + g(T(c))*μ(c)
        // = 3*0.5 + 3*0.3 + 5*0.2 = 1.5 + 0.9 + 1.0 = 3.4
        assert!((result - 3.4).abs() < 1e-10);
    }

    #[test]
    fn test_pushforward_identity() {
        let domain = SigmaAlgebra::power_set(Subset::from_slice(&["a", "b"]));
        let mu = Measure::probability(&domain, &[("a".into(), 0.6), ("b".into(), 0.4)]).unwrap();
        let f = MeasurableFunction::new(
            "id",
            &domain,
            &domain,
            &[("a".into(), "a".into()), ("b".into(), "b".into())],
        )
        .unwrap();
        let pf = pushforward("id*μ", &f, &mu, &domain, &domain).unwrap();
        assert!((pf.measure_of(&Subset::from_slice(&["a"])) - 0.6).abs() < 1e-10);
        assert!((pf.measure_of(&Subset::from_slice(&["b"])) - 0.4).abs() < 1e-10);
    }

    #[test]
    fn test_pushforward_constant() {
        let domain = SigmaAlgebra::power_set(Subset::from_slice(&["a", "b"]));
        let codomain = SigmaAlgebra::power_set(Subset::from_slice(&["x"]));
        let mu = Measure::uniform(&domain).unwrap();
        let f = MeasurableFunction::new(
            "const",
            &domain,
            &codomain,
            &[("a".into(), "x".into()), ("b".into(), "x".into())],
        )
        .unwrap();
        let pf = pushforward("const*μ", &f, &mu, &domain, &codomain).unwrap();
        assert!((pf.measure_of(&Subset::from_slice(&["x"])) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_pushforward_counting() {
        let domain = SigmaAlgebra::power_set(Subset::from_slice(&["a", "b", "c"]));
        let codomain = SigmaAlgebra::power_set(Subset::from_slice(&["x", "y"]));
        let mu = Measure::counting(&domain);
        let f = MeasurableFunction::new(
            "T",
            &domain,
            &codomain,
            &[
                ("a".into(), "x".into()),
                ("b".into(), "x".into()),
                ("c".into(), "y".into()),
            ],
        )
        .unwrap();
        let pf = pushforward("T*cnt", &f, &mu, &domain, &codomain).unwrap();
        assert!((pf.measure_of(&Subset::from_slice(&["x"])) - 2.0).abs() < 1e-10);
        assert!((pf.measure_of(&Subset::from_slice(&["y"])) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_pushforward_probability() {
        let (domain, codomain, mu, f) = setup_pushforward();
        let pf = pushforward_probability("T*μ", &f, &mu, &domain, &codomain).unwrap();
        assert!(pf.is_finite());
    }
}
