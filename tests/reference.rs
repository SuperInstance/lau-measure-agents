//! Each result is compared with a direct computation element by element.
use lau_measure_agents::*;

const NAMES: [&str; 6] = ["a", "b", "c", "d", "e", "f"];

fn rng(mut seed: u64) -> impl FnMut() -> u64 {
    move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed >> 40
    }
}

fn subset(mask: u64) -> Subset {
    let elems: Vec<&str> = (0..6)
        .filter(|i| mask >> i & 1 == 1)
        .map(|i| NAMES[i])
        .collect();
    Subset::from_slice(&elems)
}

#[test]
fn measure_of_any_set_is_the_sum_of_its_points() {
    let mut next = rng(1);
    let algebra = SigmaAlgebra::power_set(subset(63));
    for _ in 0..50 {
        let w: Vec<f64> = (0..6).map(|_| (next() % 9) as f64).collect();
        let pairs: Vec<(Subset, f64)> = (0..6).map(|i| (subset(1 << i), w[i])).collect();
        let mu = Measure::new("w", &algebra, &pairs).unwrap();
        for mask in 0..64u64 {
            let want: f64 = (0..6).filter(|i| mask >> i & 1 == 1).map(|i| w[i]).sum();
            assert_eq!(mu.measure_of(&subset(mask)), want);
        }
        assert_eq!(mu.total_mass(), w.iter().sum::<f64>());
    }
}

#[test]
fn integrals_on_a_coarse_algebra_count_whole_blocks() {
    let mut next = rng(2);
    for _ in 0..50 {
        let generator = subset(next() % 64);
        let algebra = SigmaAlgebra::generate(subset(63), std::slice::from_ref(&generator));
        let mu = Measure::counting(&algebra);
        let (inside, outside) = ((next() % 9) as f64, (next() % 9) as f64);
        let f = RealValuedFunction::new(
            NAMES
                .iter()
                .map(|&x| {
                    (
                        x,
                        if generator.contains(x) {
                            inside
                        } else {
                            outside
                        },
                    )
                })
                .collect(),
        );
        let want: f64 = NAMES.iter().map(|x| f.eval(x)).sum();
        assert_eq!(integrate(&f, &mu), want);
    }
}

#[test]
fn point_masses_at_different_points_are_singular() {
    let algebra = SigmaAlgebra::power_set(subset(63));
    let a = Measure::dirac(&algebra, "a").unwrap();
    let b = Measure::dirac(&algebra, "b").unwrap();
    assert!(a.is_singular_with(&b));
    assert!(!a.is_singular_with(&a));
}

#[test]
fn weights_that_are_not_a_probability_are_refused() {
    let algebra = SigmaAlgebra::power_set(subset(3));
    for bad in [
        [("a", -0.5), ("b", 1.5)],
        [("a", 0.5), ("z", 0.5)],
        [("a", f64::NAN), ("b", 1.0)],
    ] {
        let w: Vec<(String, f64)> = bad.iter().map(|(e, v)| (e.to_string(), *v)).collect();
        assert!(Measure::probability(&algebra, &w).is_err(), "{w:?}");
    }
}

#[test]
fn total_variation_is_the_largest_partition_sum() {
    let nu = SignedMeasure::new("s", &[(subset(1), 1.0), (subset(2), -1.0)]).unwrap();
    assert_eq!(nu.total_variation(), 2.0);
}

#[test]
fn large_power_sets_do_not_enumerate_subsets() {
    let names: Vec<String> = (0..64).map(|i| i.to_string()).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let algebra = SigmaAlgebra::power_set(Subset::from_slice(&refs));
    assert_eq!(Measure::counting(&algebra).total_mass(), 64.0);
}

#[test]
fn overlapping_intervals_are_counted_once() {
    let line = LebesgueMeasure::new(1);
    let parts = [
        Interval::new(0.0, 2.0).unwrap(),
        Interval::new(1.0, 3.0).unwrap(),
    ];
    assert_eq!(line.measure_disjoint_intervals(&parts), 3.0);
    let f = SimpleIntervalFunction::new(parts.iter().map(|i| (i.clone(), 1.0)).collect());
    assert_eq!(f.integrate(), 3.0);
}

#[test]
fn pair_names_do_not_collide() {
    assert_ne!(pair_key("a,b", "c"), pair_key("a", "b,c"));
}

#[test]
fn an_unmapped_state_matches_no_observation() {
    let space = AgentStateSpace::discrete("s", &["a", "b"]);
    let model = ObservationModel::new("m", &[("a".into(), "x".into())]);
    assert_eq!(model.likelihood("", &space).eval("b"), 0.0);
}
