//! [`AiProfile`]: everything about how a computer opponent plays, with no game-specific field.

use std::time::Duration;

use thiserror::Error;

use crate::{
    DeterminizedConfig, MAX_DEPTH, Mistakes, Opening, Recall, Score, SearchConfig, SearchFeatures,
    SearchLimits,
};

/// How many public-history entries an opponent remembers per unit of forgetfulness (see
/// [`AiProfile::recall`]).
const RECALL_SCALE: f32 = 4.0;

/// The fewest and most samples a determinized search draws per move.
const SAMPLES: (u32, u32) = (8, 48);

/// Milliseconds of the time budget per sample, before the bounds in [`SAMPLES`].
const MS_PER_SAMPLE: u32 = 50;

/// Playing-style axes, each from -1.0 to 1.0, with 0.0 neutral.
///
/// The axes are generic: each game decides what they mean through
/// [`Evaluator::set_style`](crate::Evaluator::set_style). A game may ignore them.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct StyleAxes {
    /// Prefers captures, exchanges and attacks (1.0) over safe, quiet play (-1.0).
    pub aggression: f32,
    /// Accepts unclear, open positions (1.0) rather than solid ones (-1.0).
    pub risk: f32,
    /// Values material (1.0) over position (-1.0).
    pub materialism: f32,
}

impl StyleAxes {
    /// Every axis at 0.0: the game's own tuned evaluation.
    pub const NEUTRAL: StyleAxes = StyleAxes {
        aggression: 0.0,
        risk: 0.0,
        materialism: 0.0,
    };

    /// Whether every axis is 0.0.
    #[must_use]
    pub fn is_neutral(&self) -> bool {
        *self == Self::NEUTRAL
    }
}

/// How a computer opponent plays: search strength, deliberate mistakes, evaluation noise,
/// attitude to draws, opening variety and style.
///
/// Scores use the shared scale on which one ordinary piece is worth about 100 (see
/// [`Score`](crate::Score)). Check a profile from outside with [`AiProfile::validate`].
///
/// Fields may be added: build one from [`AiProfile::FULL_STRENGTH`] with `..`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AiProfile {
    /// The deepest iteration to run, 1 to [`MAX_DEPTH`] plies.
    pub max_depth: u8,
    /// The time budget per move in milliseconds, 10 to 60 000.
    pub time_ms: u32,
    /// The chance, 0.0 to 1.0, of deliberately playing a weaker move on a turn.
    pub mistake_chance: f32,
    /// A deliberate mistake picks among the best `mistake_top_n` moves (1 to 16).
    pub mistake_top_n: u8,
    /// A deliberate mistake is at most this much worse than the best move (0 to 1000).
    pub mistake_margin: Score,
    /// The amplitude of evaluation noise: each position's score moves by up to this much
    /// either way (0 to 500).
    pub noise: Score,
    /// How much a draw is disliked (positive) or welcomed (negative), -500 to 500.
    pub contempt: Score,
    /// For this many of its first moves (0 to 30), the AI picks any move within
    /// `opening_margin` of the best, so games don't repeat.
    pub opening_moves: u8,
    /// See `opening_moves` (0 to 200).
    pub opening_margin: Score,
    /// The style axes, passed to the game's evaluator.
    pub style: StyleAxes,
}

/// A profile value outside its allowed range.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
#[error("{field} is {value}, expected {range}")]
#[non_exhaustive]
pub struct ProfileError {
    /// The field's name.
    pub field: &'static str,
    /// The value found.
    pub value: String,
    /// The allowed range.
    pub range: &'static str,
}

impl AiProfile {
    /// Full strength: no mistakes, no noise, no opening randomness, as deep as 5 seconds allow,
    /// neutral style and no contempt.
    pub const FULL_STRENGTH: AiProfile = AiProfile {
        max_depth: MAX_DEPTH,
        time_ms: 5_000,
        mistake_chance: 0.0,
        mistake_top_n: 1,
        mistake_margin: 0,
        noise: 0,
        contempt: 0,
        opening_moves: 0,
        opening_margin: 0,
        style: StyleAxes::NEUTRAL,
    };

    /// Whether this profile plays at full strength: no deliberate mistakes, no noise, no
    /// opening randomness and the deepest search its time budget allows.
    #[must_use]
    pub fn is_full_strength(&self) -> bool {
        self.mistake_chance == 0.0
            && self.noise == 0
            && self.opening_moves == 0
            && self.max_depth == MAX_DEPTH
    }

    /// Checks every value against its range.
    ///
    /// # Errors
    ///
    /// The first value that is out of range (or not a finite number).
    pub fn validate(&self) -> Result<(), ProfileError> {
        fn int(field: &'static str, v: i64, lo: i64, hi: i64, range: &'static str) -> Check {
            if (lo..=hi).contains(&v) {
                Ok(())
            } else {
                Err(ProfileError {
                    field,
                    value: v.to_string(),
                    range,
                })
            }
        }
        fn float(field: &'static str, v: f32, lo: f32, hi: f32, range: &'static str) -> Check {
            if v.is_finite() && (lo..=hi).contains(&v) {
                Ok(())
            } else {
                Err(ProfileError {
                    field,
                    value: v.to_string(),
                    range,
                })
            }
        }
        type Check = Result<(), ProfileError>;
        int(
            "max_depth",
            self.max_depth.into(),
            1,
            MAX_DEPTH.into(),
            "1 to 64",
        )?;
        int("time_ms", self.time_ms.into(), 10, 60_000, "10 to 60000")?;
        float(
            "mistake_chance",
            self.mistake_chance,
            0.0,
            1.0,
            "0.0 to 1.0",
        )?;
        int("mistake_top_n", self.mistake_top_n.into(), 1, 16, "1 to 16")?;
        int(
            "mistake_margin",
            self.mistake_margin.into(),
            0,
            1_000,
            "0 to 1000",
        )?;
        int("noise", self.noise.into(), 0, 500, "0 to 500")?;
        int("contempt", self.contempt.into(), -500, 500, "-500 to 500")?;
        int("opening_moves", self.opening_moves.into(), 0, 30, "0 to 30")?;
        int(
            "opening_margin",
            self.opening_margin.into(),
            0,
            200,
            "0 to 200",
        )?;
        let s = &self.style;
        float("style.aggression", s.aggression, -1.0, 1.0, "-1.0 to 1.0")?;
        float("style.risk", s.risk, -1.0, 1.0, "-1.0 to 1.0")?;
        float("style.materialism", s.materialism, -1.0, 1.0, "-1.0 to 1.0")?;
        Ok(())
    }

    /// The search configuration that plays this profile. `seed` makes every random choice
    /// repeatable; `None` seeds from the operating system. The style is not part of it: apply
    /// it to the evaluator with [`Evaluator::set_style`](crate::Evaluator::set_style), as
    /// [`AiController::with_profile`](crate::AiController::with_profile) does.
    #[must_use]
    pub fn search_config(&self, seed: Option<u64>) -> SearchConfig {
        // Deeper, longer searches get a bigger transposition table.
        let tt_mib: usize = match self.time_ms {
            0..=399 => 2,
            400..=1_499 => 8,
            1_500..=2_999 => 32,
            _ => 64,
        };
        SearchConfig {
            limits: SearchLimits {
                max_depth: Some(self.max_depth.clamp(1, MAX_DEPTH)),
                time: Some(Duration::from_millis(self.time_ms.into())),
            },
            mistakes: Mistakes {
                chance: if self.mistake_chance.is_finite() {
                    self.mistake_chance.clamp(0.0, 1.0)
                } else {
                    0.0
                },
                top_n: self.mistake_top_n.into(),
                margin: self.mistake_margin.max(0),
            },
            opening: Opening {
                moves: self.opening_moves,
                margin: self.opening_margin.max(0),
            },
            noise: self.noise.max(0),
            contempt: self.contempt,
            tt_bytes: tt_mib << 20,
            features: SearchFeatures::ALL,
            seed,
            turn_horizon: false,
        }
    }

    /// How much of the public history this profile remembers in a game with hidden
    /// information. The mistakes and noise that make an opponent weaker also make it
    /// forgetful: with forgetfulness `f = mistake_chance + noise / 1000`, it
    /// remembers the last `ceil(4 / f)` entries; with no mistakes and no noise, everything.
    /// With 60% mistakes and noise 120 that is 6 entries; with 4% and noise 5 it is 89.
    #[must_use]
    pub fn recall(&self) -> Recall {
        let mistakes = if self.mistake_chance.is_finite() {
            self.mistake_chance.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let noise = self.noise.clamp(0, 500) as f32 / 1000.0;
        let forgetfulness = mistakes + noise;
        if forgetfulness <= 0.0 {
            return Recall::Perfect;
        }
        let entries = (RECALL_SCALE / forgetfulness).ceil();
        // The bounds make the conversion exact.
        Recall::Last(entries.clamp(1.0, f32::from(u16::MAX)) as u16)
    }

    /// The determinized-search configuration that plays this profile in a game with hidden
    /// information: [`search_config`](AiProfile::search_config) for the
    /// whole move, one sample per 50 ms of the time budget (8 to 48), and
    /// [`recall`](AiProfile::recall).
    #[must_use]
    pub fn determinized_config(&self, seed: Option<u64>) -> DeterminizedConfig {
        let (fewest, most) = SAMPLES;
        let samples = (self.time_ms / MS_PER_SAMPLE).clamp(fewest, most);
        DeterminizedConfig {
            samples: u16::try_from(samples).unwrap_or(u16::MAX),
            search: self.search_config(seed),
            recall: self.recall(),
        }
    }
}

impl Default for AiProfile {
    fn default() -> Self {
        Self::FULL_STRENGTH
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_strength_is_valid_and_has_no_imperfection() {
        let p = AiProfile::FULL_STRENGTH;
        assert_eq!(p.validate(), Ok(()));
        assert!(p.is_full_strength());
        let c = p.search_config(Some(1));
        assert!(!c.mistakes.enabled());
        assert!(!c.opening.enabled());
        assert_eq!(c.noise, 0);
        assert_eq!(c.limits.effective_depth(), MAX_DEPTH);
    }

    #[test]
    fn out_of_range_values_are_caught() {
        let bad = [
            AiProfile {
                max_depth: 0,
                ..AiProfile::FULL_STRENGTH
            },
            AiProfile {
                time_ms: 5,
                ..AiProfile::FULL_STRENGTH
            },
            AiProfile {
                mistake_chance: 1.5,
                ..AiProfile::FULL_STRENGTH
            },
            AiProfile {
                mistake_chance: f32::NAN,
                ..AiProfile::FULL_STRENGTH
            },
            AiProfile {
                mistake_top_n: 0,
                ..AiProfile::FULL_STRENGTH
            },
            AiProfile {
                noise: -1,
                ..AiProfile::FULL_STRENGTH
            },
            AiProfile {
                contempt: 900,
                ..AiProfile::FULL_STRENGTH
            },
            AiProfile {
                style: StyleAxes {
                    aggression: 1.1,
                    ..StyleAxes::NEUTRAL
                },
                ..AiProfile::FULL_STRENGTH
            },
        ];
        for p in bad {
            assert!(p.validate().is_err(), "{p:?}");
        }
        let err = AiProfile {
            noise: 600,
            ..AiProfile::FULL_STRENGTH
        }
        .validate()
        .unwrap_err();
        assert_eq!(err.field, "noise");
    }

    #[test]
    fn imperfections_reach_the_search_config() {
        let p = AiProfile {
            max_depth: 3,
            time_ms: 200,
            mistake_chance: 0.25,
            mistake_top_n: 3,
            mistake_margin: 80,
            noise: 20,
            contempt: -10,
            opening_moves: 4,
            opening_margin: 15,
            style: StyleAxes::NEUTRAL,
        };
        assert_eq!(p.validate(), Ok(()));
        assert!(!p.is_full_strength());
        let c = p.search_config(None);
        assert_eq!(c.limits.effective_depth(), 3);
        assert!(c.mistakes.enabled());
        assert!(c.opening.enabled());
        assert_eq!((c.noise, c.contempt), (20, -10));
    }

    #[test]
    fn mistakes_and_noise_make_a_character_forgetful() {
        assert_eq!(AiProfile::FULL_STRENGTH.recall(), Recall::Perfect);
        let profile = |mistake_chance, noise| AiProfile {
            mistake_chance,
            noise,
            mistake_top_n: 3,
            mistake_margin: 50,
            ..AiProfile::FULL_STRENGTH
        };
        assert_eq!(profile(0.6, 120).recall(), Recall::Last(6));
        assert_eq!(profile(0.3, 40).recall(), Recall::Last(12));
        assert_eq!(profile(0.04, 5).recall(), Recall::Last(89));
        assert_eq!(profile(0.0, 1).recall(), Recall::Last(4000));
        assert_eq!(profile(1.0, 500).recall(), Recall::Last(3));
        // Weaker never remembers more.
        let mut last = u16::MAX;
        for step in 1..=20 {
            let f = step as f32 * 0.05;
            let Recall::Last(n) = profile(f, 0).recall() else {
                panic!("forgetful");
            };
            assert!(n <= last);
            last = n;
        }
    }

    #[test]
    fn the_determinized_config_follows_the_profile() {
        let p = AiProfile {
            time_ms: 1_000,
            mistake_chance: 0.1,
            mistake_top_n: 2,
            mistake_margin: 40,
            ..AiProfile::FULL_STRENGTH
        };
        let c = p.determinized_config(Some(3));
        assert_eq!(c.samples, 20);
        assert_eq!(c.search, p.search_config(Some(3)));
        assert_eq!(c.recall, Recall::Last(40));
        let quick = AiProfile {
            time_ms: 10,
            ..AiProfile::FULL_STRENGTH
        };
        assert_eq!(quick.determinized_config(None).samples, 8);
        assert_eq!(
            AiProfile::FULL_STRENGTH.determinized_config(None).samples,
            48
        );
    }
}
