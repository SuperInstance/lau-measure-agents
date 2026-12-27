//! Basic example for `lau-measure-agents`, from the README quick-start (verified as a doctest where the crate includes it).
#![allow(unused_variables, unused_mut)]

use lau_measure_agents::*;

fn main() {
    // --- Sigma-algebra ---
    let universal = Subset::from_slice(&["sunny", "cloudy", "rainy"]);
    let algebra = SigmaAlgebra::power_set(universal);

    // --- Measure (probability) ---
    let weather = Measure::probability(
        &algebra,
        &[
            ("sunny".into(), 0.5),
            ("cloudy".into(), 0.3),
            ("rainy".into(), 0.2),
        ],
    )
    .unwrap();

    // --- Measurable function (observation) ---
    let sky = SigmaAlgebra::power_set(Subset::from_slice(&["bright", "dim"]));
    let obs_fn = MeasurableFunction::new(
        "sky_obs",
        &algebra,
        &sky,
        &[
            ("sunny".into(), "bright".into()),
            ("cloudy".into(), "dim".into()),
            ("rainy".into(), "dim".into()),
        ],
    )
    .unwrap();

    // Preimage: obs⁻¹({"dim"}) = {"cloudy", "rainy"}
    let dim_set = Subset::from_slice(&["dim"]);
    assert_eq!(
        obs_fn.preimage(&dim_set),
        Subset::from_slice(&["cloudy", "rainy"])
    );

    // --- Lebesgue integral ---
    let utility = RealValuedFunction::new(vec![("sunny", 10.0), ("cloudy", 3.0), ("rainy", -2.0)]);
    let expected = integrate(&utility, &weather);
    // = 10*0.5 + 3*0.3 + (-2)*0.2 = 5.5

    // --- Agent with beliefs ---
    let space = AgentStateSpace::discrete("weather", &["sunny", "cloudy", "rainy"]);
    let belief = BeliefState::uniform(&space);
    let utility_fn = UtilityFunction::new(vec![("sunny", 10.0), ("cloudy", 3.0), ("rainy", -2.0)]);
    let model = ObservationModel::new(
        "sky",
        &[
            ("sunny".into(), "bright".into()),
            ("cloudy".into(), "dim".into()),
            ("rainy".into(), "dim".into()),
        ],
    );
    let agent = Agent::new("planner", model, utility_fn);
    let eu = agent.expected_utility(&belief, &space);

    // --- Pushforward measure ---
    let pushed = pushforward("sky_dist", &obs_fn, &weather, &algebra, &sky).unwrap();
    assert!((pushed.measure_of(&dim_set) - 0.5).abs() < 1e-12);

    // --- Radon-Nikodym ---
    let prior = Measure::uniform(&algebra).unwrap();
    let elements: Vec<String> = vec!["sunny".into(), "cloudy".into(), "rainy".into()];
    let rn = RadonNikodymDerivative::compute(&weather, &prior, &elements).unwrap();
    assert!((rn.eval("sunny") - 1.5).abs() < 1e-12);
    println!("lau-measure-agents basic example ok");
}
