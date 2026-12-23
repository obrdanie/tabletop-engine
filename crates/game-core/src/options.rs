//! Rule options: switches a game offers before it starts, described as data.
//!
//! A game lists its options as [`RuleOption`] values and implements [`RuleOptions`] for its
//! rules. A program draws the controls, remembers the choice and shows it online from that data
//! alone. The choice ends up in the game's own `Rules`, so the rules code, the AI and every
//! netplay peer use the same one.

use std::collections::BTreeMap;

/// The value of one option.
///
/// Only on/off options exist so far. A choice from a list or a number would be a new variant,
/// with a new constructor on [`RuleOption`] holding what it may be.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum OptionValue {
    /// A switch: on or off.
    On(bool),
}

impl OptionValue {
    /// Whether this is a switch that is on.
    #[must_use]
    pub const fn is_on(self) -> bool {
        matches!(self, OptionValue::On(true))
    }

    /// The value of the same kind that an option has while it cannot apply.
    const fn off(self) -> Self {
        match self {
            OptionValue::On(_) => OptionValue::On(false),
        }
    }
}

/// One rule a player may change before a game starts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct RuleOption {
    /// A stable identifier, unique within the game. Settings files hold it: never rename it.
    pub id: &'static str,
    /// The name shown beside the control.
    pub label: &'static str,
    /// A short explanation.
    pub help: &'static str,
    /// The value when nobody chose one. It also says which kind of value the option takes.
    pub default: OptionValue,
    /// The ids of the options this one builds on: it applies only while at least one of them
    /// is on. Empty when it always applies.
    pub needs: &'static [&'static str],
}

impl RuleOption {
    /// An on/off option.
    #[must_use]
    pub const fn switch(
        id: &'static str,
        label: &'static str,
        help: &'static str,
        default: bool,
    ) -> Self {
        RuleOption {
            id,
            label,
            help,
            default: OptionValue::On(default),
            needs: &[],
        }
    }

    /// The same option, applying only while at least one of the options `ids` is on.
    #[must_use]
    pub const fn needing(mut self, ids: &'static [&'static str]) -> Self {
        self.needs = ids;
        self
    }

    /// Whether `value` is of the kind this option takes.
    #[must_use]
    pub fn accepts(&self, value: OptionValue) -> bool {
        match (self.default, value) {
            (OptionValue::On(_), OptionValue::On(_)) => true,
        }
    }
}

/// The values chosen for a game's options, by option id.
///
/// Only values that differ from the defaults are kept, so the empty value is "all defaults",
/// and an id or a kind of value a game does not know changes nothing.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct OptionValues(BTreeMap<String, OptionValue>);

impl OptionValues {
    /// The value chosen for `option`, whether or not it can apply now: see
    /// [`effective`](Self::effective).
    #[must_use]
    pub fn chosen(&self, option: &RuleOption) -> OptionValue {
        self.0
            .get(option.id)
            .copied()
            .filter(|value| option.accepts(*value))
            .unwrap_or(option.default)
    }

    /// Chooses `value` for `option`. A value of the wrong kind is ignored.
    pub fn set(&mut self, option: &RuleOption, value: OptionValue) {
        if value == option.default {
            self.0.remove(option.id);
        } else if option.accepts(value) {
            self.0.insert(option.id.to_owned(), value);
        }
    }

    /// Whether `option`, one of `options`, can apply: nothing it needs is missing.
    #[must_use]
    pub fn applies(&self, options: &[RuleOption], option: &RuleOption) -> bool {
        self.applies_within(options, option, options.len())
    }

    /// `depth` ends the search if options were to need each other in a circle.
    fn applies_within(&self, options: &[RuleOption], option: &RuleOption, depth: usize) -> bool {
        option.needs.is_empty()
            || (depth > 0
                && options.iter().any(|other| {
                    option.needs.contains(&other.id)
                        && self.chosen(other).is_on()
                        && self.applies_within(options, other, depth - 1)
                }))
    }

    /// The value `option`, one of `options`, has in a game: the one chosen, or off when it
    /// cannot apply.
    #[must_use]
    pub fn effective(&self, options: &[RuleOption], option: &RuleOption) -> OptionValue {
        let chosen = self.chosen(option);
        if self.applies(options, option) {
            chosen
        } else {
            chosen.off()
        }
    }

    /// The values a game with `options` is played with: each option's
    /// [`effective`](Self::effective) value, and nothing else. Two choices that play the same
    /// resolve to equal values.
    #[must_use]
    pub fn resolved(&self, options: &[RuleOption]) -> OptionValues {
        let mut resolved = OptionValues::default();
        for option in options {
            resolved.set(option, self.effective(options, option));
        }
        resolved
    }

    /// Whether every option has its default.
    #[must_use]
    pub fn is_default(&self) -> bool {
        self.0.is_empty()
    }

    /// The values that differ from the defaults, by option id.
    pub fn iter(&self) -> impl Iterator<Item = (&str, OptionValue)> {
        self.0.iter().map(|(id, value)| (id.as_str(), *value))
    }
}

/// Implemented by the `Rules` of a game that offers options.
///
/// # Contract
///
/// - `options` depends only on the variant, never on the values chosen, and its ids are unique.
/// - After `set_option_values(v)`, `option_values()` equals `v.resolved(options())`, and rules
///   that were playable before still are.
/// - `Game::new` refuses rules whose options contradict each other, as it does any others: they
///   may come from a peer.
pub trait RuleOptions {
    /// The options this variant offers, in the order they are shown; empty for none.
    fn options(&self) -> &'static [RuleOption];

    /// The values in these rules.
    fn option_values(&self) -> OptionValues;

    /// Puts `values` into these rules, with an option that cannot apply turned off. Unknown ids
    /// are ignored and missing ones get their default.
    fn set_option_values(&mut self, values: &OptionValues);
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPTIONS: &[RuleOption] = &[
        RuleOption::switch("a", "A", "", true),
        RuleOption::switch("b", "B", "", false),
        RuleOption::switch("c", "C", "", true).needing(&["a", "b"]),
        RuleOption::switch("d", "D", "", true).needing(&["c"]),
    ];
    const A: RuleOption = OPTIONS[0];
    const B: RuleOption = OPTIONS[1];
    const C: RuleOption = OPTIONS[2];
    const D: RuleOption = OPTIONS[3];
    const ON: OptionValue = OptionValue::On(true);
    const OFF: OptionValue = OptionValue::On(false);

    #[test]
    fn only_changes_are_kept() {
        let mut values = OptionValues::default();
        assert!(values.is_default());
        assert_eq!((values.chosen(&A), values.chosen(&B)), (ON, OFF));
        values.set(&A, OFF);
        assert_eq!(values.iter().collect::<Vec<_>>(), [("a", OFF)]);
        values.set(&A, ON);
        assert!(values.is_default());
    }

    #[test]
    fn an_option_applies_while_one_it_needs_is_on_and_keeps_its_choice() {
        let mut values = OptionValues::default();
        assert!(values.applies(OPTIONS, &D));
        values.set(&A, OFF);
        // D needs C, which needs A or B.
        assert!(!values.applies(OPTIONS, &C) && !values.applies(OPTIONS, &D));
        assert_eq!(
            (values.chosen(&C), values.effective(OPTIONS, &C)),
            (ON, OFF)
        );
        let resolved = values.resolved(OPTIONS);
        assert_eq!(resolved.iter().count(), 3);
        assert_eq!(resolved.resolved(OPTIONS), resolved);
        values.set(&B, ON);
        assert_eq!(values.effective(OPTIONS, &D), ON);
    }

    #[test]
    fn unknown_ids_and_circles_are_harmless() {
        let mut values = OptionValues::default();
        values.set(&RuleOption::switch("gone", "", "", true), OFF);
        assert!(values.resolved(OPTIONS).is_default());
        const CIRCLE: &[RuleOption] = &[
            RuleOption::switch("x", "", "", true).needing(&["y"]),
            RuleOption::switch("y", "", "", true).needing(&["x"]),
        ];
        assert!(!OptionValues::default().applies(CIRCLE, &CIRCLE[0]));
    }
}
