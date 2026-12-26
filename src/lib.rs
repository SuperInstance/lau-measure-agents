//! # lau-measure-agents
//!
//! Measure theory for agents — the rigorous foundation of integration and probability.
//!
//! This crate provides:
//! - **Sigma-algebras**: countable unions/intersections/complements
//! - **Measures**: non-negative countably additive set functions
//! - **Lebesgue measure**: the standard measure on R^n
//! - **Measurable functions**: functions between measurable spaces
//! - **Lebesgue integral**: with monotone/dominated convergence and Fatou's lemma
//! - **Product measure**: Fubini's theorem
//! - **Radon-Nikodym theorem**: densities when ν ≪ μ
//! - **Lebesgue decomposition**: ν = ν_ac + ν_singular
//! - **Riesz representation**: positive linear functionals as integrals
//! - **Pushforward measure**: measure induced by a measurable map
//! - **Agent applications**: observations as measurable functions, belief updates via Radon-Nikodym

pub mod agent;
pub mod decomposition;
pub mod integral;
pub mod lebesgue;
pub mod measurable_function;
pub mod measure;
pub mod product;
pub mod pushforward;
pub mod radon_nikodym;
pub mod riesz;
pub mod sigma_algebra;

pub use agent::*;
pub use decomposition::*;
pub use integral::*;
pub use lebesgue::*;
pub use measurable_function::*;
pub use measure::*;
pub use product::*;
pub use pushforward::*;
pub use radon_nikodym::*;
pub use riesz::*;
pub use sigma_algebra::*;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
