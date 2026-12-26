//! Sigma-algebras: the foundational structure of measure theory.
//!
//! A σ-algebra on a set X is a collection of subsets containing ∅ and X,
//! closed under complements and countable unions (hence also countable intersections).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};

/// A set element represented as a string for generality.
pub type Element = String;

/// A subset of the underlying space, represented as a sorted set of elements.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord)]
pub struct Subset(pub BTreeSet<Element>);

impl Hash for Subset {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for elem in &self.0 {
            elem.hash(state);
        }
    }
}

impl Subset {
    /// Create an empty set.
    pub fn empty() -> Self {
        Subset(BTreeSet::new())
    }

    /// Create from a slice of elements.
    pub fn from_slice(elems: &[&str]) -> Self {
        Subset(elems.iter().map(|s| s.to_string()).collect())
    }

    /// Union of two subsets.
    pub fn union(&self, other: &Self) -> Self {
        Subset(self.0.union(&other.0).cloned().collect())
    }

    /// Intersection of two subsets.
    pub fn intersection(&self, other: &Self) -> Self {
        Subset(self.0.intersection(&other.0).cloned().collect())
    }

    /// Difference: elements in self but not in other.
    pub fn difference(&self, other: &Self) -> Self {
        Subset(self.0.difference(&other.0).cloned().collect())
    }

    /// Complement relative to the universal set.
    pub fn complement(&self, universal: &Self) -> Self {
        universal.difference(self)
    }

    /// Is this the empty set?
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Cardinality.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Does it contain an element?
    pub fn contains(&self, elem: &str) -> bool {
        self.0.contains(elem)
    }

    /// Is self a subset of other?
    pub fn is_subset_of(&self, other: &Self) -> bool {
        self.0.is_subset(&other.0)
    }
}

/// A sigma-algebra on a finite (or countably represented) set.
///
/// Stores the universal set and the collection of measurable subsets.
/// A sigma-algebra on a finite set, stored as its atoms: the measurable sets
/// are exactly the unions of atoms, so they never have to be listed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SigmaAlgebra {
    universal: Subset,
    atoms: Vec<Subset>,
}

/// Is `s` exactly a union of some of the disjoint `blocks`?
pub(crate) fn is_union_of<'a>(s: &Subset, blocks: impl Iterator<Item = &'a Subset>) -> bool {
    let mut covered = 0;
    for block in blocks {
        let inside = block.0.iter().filter(|e| s.0.contains(*e)).count();
        if inside == block.len() {
            covered += inside;
        } else if inside > 0 {
            return false;
        }
    }
    covered == s.len()
}

impl SigmaAlgebra {
    /// Largest number of atoms for which [`Self::measurable_sets`] lists the sets.
    pub const MAX_LISTED_ATOMS: usize = 16;

    pub fn trivial(universal: Subset) -> Self {
        let atoms = if universal.is_empty() {
            vec![]
        } else {
            vec![universal.clone()]
        };
        SigmaAlgebra { universal, atoms }
    }

    pub fn power_set(universal: Subset) -> Self {
        let atoms = universal
            .0
            .iter()
            .map(|e| Subset(BTreeSet::from([e.clone()])))
            .collect();
        SigmaAlgebra { universal, atoms }
    }

    /// The smallest sigma-algebra containing the generators. Elements of a
    /// generator that are outside `universal` are ignored.
    pub fn generate(universal: Subset, generators: &[Subset]) -> Self {
        // Two elements share an atom when every generator treats them alike.
        let mut blocks: BTreeMap<Vec<bool>, BTreeSet<Element>> = BTreeMap::new();
        for e in &universal.0 {
            let signature = generators.iter().map(|g| g.0.contains(e)).collect();
            blocks.entry(signature).or_default().insert(e.clone());
        }
        let mut atoms: Vec<Subset> = blocks.into_values().map(Subset).collect();
        atoms.sort();
        SigmaAlgebra { universal, atoms }
    }

    /// `atoms` must partition `universal`.
    pub(crate) fn from_atoms(universal: Subset, mut atoms: Vec<Subset>) -> Self {
        atoms.retain(|a| !a.is_empty());
        atoms.sort();
        SigmaAlgebra { universal, atoms }
    }

    pub fn universal(&self) -> &Subset {
        &self.universal
    }

    pub fn atoms(&self) -> &[Subset] {
        &self.atoms
    }

    /// The atom holding `elem`, if it is in the space.
    pub fn atom_of(&self, elem: &str) -> Option<&Subset> {
        self.atoms.iter().find(|a| a.contains(elem))
    }

    /// Number of measurable sets, `usize::MAX` if it does not fit.
    pub fn size(&self) -> usize {
        u32::try_from(self.atoms.len())
            .ok()
            .and_then(|n| 1usize.checked_shl(n))
            .unwrap_or(usize::MAX)
    }

    pub fn is_measurable(&self, s: &Subset) -> bool {
        is_union_of(s, self.atoms.iter())
    }

    /// All measurable sets, or `None` above [`Self::MAX_LISTED_ATOMS`] atoms.
    pub fn measurable_sets(&self) -> Option<Vec<Subset>> {
        if self.atoms.len() > Self::MAX_LISTED_ATOMS {
            return None;
        }
        let mut sets = vec![Subset::empty()];
        for atom in &self.atoms {
            let with: Vec<Subset> = sets.iter().map(|s| s.union(atom)).collect();
            sets.extend(with);
        }
        Some(sets)
    }

    /// The atoms are non-empty, disjoint and cover the space. Useful after loading.
    pub fn validate(&self) -> bool {
        let mut seen = BTreeSet::new();
        self.atoms
            .iter()
            .all(|a| !a.is_empty() && a.0.iter().all(|e| seen.insert(e)))
            && seen.len() == self.universal.len()
            && seen.iter().all(|e| self.universal.0.contains(*e))
    }

    pub fn countable_union(&self, sets: &[Subset]) -> Result<Subset, String> {
        let mut result = Subset::empty();
        for s in sets {
            if !self.is_measurable(s) {
                return Err("Set is not measurable".to_string());
            }
            result = result.union(s);
        }
        Ok(result)
    }

    pub fn countable_intersection(&self, sets: &[Subset]) -> Result<Subset, String> {
        let mut result = self.universal.clone();
        for s in sets {
            if !self.is_measurable(s) {
                return Err("Set is not measurable".to_string());
            }
            result = result.intersection(s);
        }
        Ok(result)
    }

    pub fn complement(&self, s: &Subset) -> Result<Subset, String> {
        if !self.is_measurable(s) {
            return Err("Set is not measurable".to_string());
        }
        Ok(s.complement(&self.universal))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasurableSpace {
    algebra: SigmaAlgebra,
}

impl MeasurableSpace {
    pub fn new(algebra: SigmaAlgebra) -> Self {
        MeasurableSpace { algebra }
    }

    pub fn sigma_algebra(&self) -> &SigmaAlgebra {
        &self.algebra
    }

    pub fn universal(&self) -> &Subset {
        self.algebra.universal()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_and_universal() {
        let u = Subset::from_slice(&["a", "b", "c"]);
        let sa = SigmaAlgebra::trivial(u.clone());
        assert!(sa.validate());
        assert_eq!(sa.size(), 2);
        assert!(sa.is_measurable(&Subset::empty()));
        assert!(sa.is_measurable(&u));
    }

    #[test]
    fn test_power_set() {
        let u = Subset::from_slice(&["a", "b"]);
        let sa = SigmaAlgebra::power_set(u);
        assert!(sa.validate());
        assert_eq!(sa.size(), 4); // 2^2
    }

    #[test]
    fn test_power_set_three() {
        let u = Subset::from_slice(&["a", "b", "c"]);
        let sa = SigmaAlgebra::power_set(u);
        assert!(sa.validate());
        assert_eq!(sa.size(), 8);
    }

    #[test]
    fn test_generated_algebra() {
        let u = Subset::from_slice(&["a", "b", "c"]);
        let gen = Subset::from_slice(&["a"]);
        let sa = SigmaAlgebra::generate(u.clone(), &[gen]);
        assert!(sa.validate());
        // Should contain: ∅, {a}, {b,c}, {a,b,c}
        assert_eq!(sa.size(), 4);
    }

    #[test]
    fn test_countable_union() {
        let u = Subset::from_slice(&["a", "b", "c"]);
        let sa = SigmaAlgebra::power_set(u);
        let s1 = Subset::from_slice(&["a"]);
        let s2 = Subset::from_slice(&["b"]);
        let result = sa.countable_union(&[s1, s2]).unwrap();
        assert_eq!(result, Subset::from_slice(&["a", "b"]));
    }

    #[test]
    fn test_countable_intersection() {
        let u = Subset::from_slice(&["a", "b", "c"]);
        let sa = SigmaAlgebra::power_set(u);
        let s1 = Subset::from_slice(&["a", "b"]);
        let s2 = Subset::from_slice(&["b", "c"]);
        let result = sa.countable_intersection(&[s1, s2]).unwrap();
        assert_eq!(result, Subset::from_slice(&["b"]));
    }

    #[test]
    fn test_complement() {
        let u = Subset::from_slice(&["a", "b", "c"]);
        let sa = SigmaAlgebra::power_set(u);
        let s = Subset::from_slice(&["a", "b"]);
        let comp = sa.complement(&s).unwrap();
        assert_eq!(comp, Subset::from_slice(&["c"]));
    }

    #[test]
    fn test_subset_operations() {
        let s1 = Subset::from_slice(&["a", "b"]);
        let s2 = Subset::from_slice(&["b", "c"]);
        assert_eq!(s1.union(&s2), Subset::from_slice(&["a", "b", "c"]));
        assert_eq!(s1.intersection(&s2), Subset::from_slice(&["b"]));
        assert_eq!(s1.difference(&s2), Subset::from_slice(&["a"]));
    }

    #[test]
    fn test_subset_contains() {
        let s = Subset::from_slice(&["a", "b"]);
        assert!(s.contains("a"));
        assert!(!s.contains("c"));
    }

    #[test]
    fn test_subset_is_subset_of() {
        let s1 = Subset::from_slice(&["a"]);
        let s2 = Subset::from_slice(&["a", "b"]);
        assert!(s1.is_subset_of(&s2));
        assert!(!s2.is_subset_of(&s1));
    }

    #[test]
    fn test_trivial_algebra_two_elements() {
        let u = Subset::from_slice(&["x", "y"]);
        let sa = SigmaAlgebra::trivial(u);
        assert!(sa.validate());
        assert!(!sa.is_measurable(&Subset::from_slice(&["x"])));
    }

    #[test]
    fn test_measurable_space() {
        let u = Subset::from_slice(&["a", "b"]);
        let sa = SigmaAlgebra::power_set(u);
        let ms = MeasurableSpace::new(sa);
        assert_eq!(ms.universal().len(), 2);
    }
}
