//! Determinized search (perfect-information Monte Carlo) for games with hidden information.
//!
//! A computer seat in a [`HiddenInfo`] game decides from its view alone: it forgets what its
//! [`Recall`] does not keep, samples full states consistent with the view with
//! [`HiddenInfo::determinize`], scores every legal move in each sample with the ordinary
//! [`Searcher`], and plays the move with the best average score. It never sees the true
//! state.

use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use tabletop_core::{HiddenInfo, PlayerId, SplitMix64};

use crate::search::roll;
use crate::{
    Evaluator, Mistakes, Opening, Score, SearchConfig, SearchLimits, Searcher, mate_distance,
};

/// How much of the public history a computer seat remembers when it determinizes.
///
/// Weaker opponents forget older entries: a seat that forgot who asked for
/// sevens deals its samples as if it never saw the question. What an "entry" is belongs to
/// the game ([`HiddenInfoEvaluator::forget`]); in Go Fish, for example, a question and its answer.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Recall {
    /// Everything is remembered.
    #[default]
    Perfect,
    /// Only the most recent entries, this many of them.
    Last(u16),
}

/// An [`Evaluator`] for a game with hidden information, which the determinized search
/// needs.
///
/// Everything a determinized search scores is a sampled full state, so the ordinary
/// evaluator does that work. This trait adds what only a hidden-information game can say:
/// how its view looks to a seat that remembers less.
pub trait HiddenInfoEvaluator<G: HiddenInfo>: Evaluator<G> {
    /// `view` as `viewer` remembers it under `recall`: the same view with the older entries
    /// of its public history dropped, so that `determinize` no longer respects them. What the
    /// viewer can see now (its own hand, sizes, books, whose turn it is) is never forgotten.
    ///
    /// The result must stay a view `determinize` accepts. The default forgets nothing.
    fn forget(&self, game: &G, view: &G::View, viewer: PlayerId, recall: Recall) -> G::View {
        let _ = (game, viewer, recall);
        view.clone()
    }

    /// The deepest the search of one sampled state may go, below the profile's own depth;
    /// `None` (the default) leaves the profile's depth.
    ///
    /// In a sample every hidden card is in plain sight, so every ply after the first is
    /// decided by a player who sees them all. A game in which moves reveal hidden cards (an
    /// answer, a draw) should stop early, typically after one ply, and let its evaluator
    /// score what the first move revealed from public knowledge. Go Fish is such a game. One in
    /// which play reveals little (tricks from hands dealt at the start) can search deep.
    fn sample_depth(&self) -> Option<u8> {
        None
    }

    /// Whether the search of a sample goes on past the end of the searching player's turn
    /// into the other players' replies. `false` (the default) stops there
    /// ([`SearchConfig::turn_horizon`]): in a sample the other players would reply as if
    /// they could see the searching player's hand. A game whose other seats follow fixed
    /// rules (a blackjack dealer) or whose hidden information is slight may return `true`.
    fn searches_replies(&self) -> bool {
        false
    }
}

/// Everything that configures a [`DeterminizedSearcher`].
///
/// Fields may be added: build one from [`DeterminizedConfig::default`] with `..`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DeterminizedConfig {
    /// How many full states are sampled per move (at least 1).
    pub samples: u16,
    /// The search: `limits` are for the whole move and are shared out evenly between the
    /// samples (the depth applies to each sample); `mistakes` and `opening` are applied to
    /// the averaged scores; `noise`, `contempt`, `features` and `tt_bytes` go to the search
    /// of each sample; `seed` seeds the samples and every random choice.
    pub search: SearchConfig,
    /// How much of the public history is remembered.
    pub recall: Recall,
}

impl Default for DeterminizedConfig {
    /// 16 samples, the default search, perfect recall.
    fn default() -> Self {
        DeterminizedConfig {
            samples: 16,
            search: SearchConfig::default(),
            recall: Recall::Perfect,
        }
    }
}

impl DeterminizedConfig {
    /// The configuration of the search of one sample, with the limits `evaluator` sets
    /// ([`HiddenInfoEvaluator::sample_depth`], [`HiddenInfoEvaluator::searches_replies`]).
    fn sample_config<G: HiddenInfo>(
        &self,
        evaluator: &impl HiddenInfoEvaluator<G>,
    ) -> SearchConfig {
        let samples = u32::from(self.samples.max(1));
        let max_depth = match (self.search.limits.max_depth, evaluator.sample_depth()) {
            (Some(depth), Some(cap)) => Some(depth.min(cap.max(1))),
            (None, cap) => cap.map(|cap| cap.max(1)),
            (depth, None) => depth,
        };
        SearchConfig {
            limits: SearchLimits {
                max_depth,
                time: self.search.limits.time.map(|t| t / samples),
            },
            mistakes: Mistakes::NONE,
            opening: Opening::NONE,
            seed: self.search.seed.map(|seed| seed ^ SAMPLE_SEARCH_SALT),
            turn_horizon: !evaluator.searches_replies(),
            ..self.search
        }
    }
}

/// Mixed into the seed of the per-sample searcher, so that its noise salt differs from the
/// sampling generator's draws.
const SAMPLE_SEARCH_SALT: u64 = 0xD37E_A111_5EA2_C400;

/// The value of a forced win in the averaged scores, less its distance in plies. Averaging
/// raw mate scores would let one sampled forced win outweigh any number of samples with a
/// good position; this keeps a win worth a lot (two hundred pieces on the shared scale) while
/// a heuristic score still counts.
const DECISIVE: i64 = 20_000;

/// Heuristic scores are clamped to this before averaging, below [`DECISIVE`].
const HEURISTIC_LIMIT: i64 = DECISIVE / 2;

/// The averaged score at or above which the move won in every sample: it is played without
/// deliberate mistakes.
const CERTAIN_WIN: i64 = DECISIVE - 1_000;

/// A sample's score on the averaging scale.
fn expected(score: Score) -> i64 {
    match mate_distance(score) {
        Some(plies) => {
            let value = DECISIVE - i64::from(plies.min(1_000));
            if score > 0 { value } else { -value }
        }
        _ => i64::from(score).clamp(-HEURISTIC_LIMIT, HEURISTIC_LIMIT),
    }
}

/// What a determinized search found.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct DeterminizedResult<M> {
    /// The move to play: a legal move of every sampled state. `None` only when the sampled
    /// states have no legal move (the game is over).
    pub best_move: Option<M>,
    /// The averaged score of the move played, from the viewer's point of view. A forced win
    /// in every sample averages to just under 20,000, a forced loss to just above -20,000.
    pub score: Score,
    /// Every move scored in every sample, with its averaged score, best first.
    pub moves: Vec<(M, Score)>,
    /// How many samples were searched.
    pub samples: u16,
    /// The shallowest depth completed by the search of a sample.
    pub depth: u8,
    /// The number of positions visited in all samples.
    pub nodes: u64,
    /// The wall-clock time the search took.
    pub elapsed: Duration,
}

/// The running total of one move's scores.
struct Tally<M> {
    mv: M,
    sum: i64,
    count: u32,
}

impl<M> Tally<M> {
    fn average(&self) -> i64 {
        self.sum / i64::from(self.count.max(1))
    }
}

/// Determinized search: perfect-information Monte Carlo over a [`Searcher`].
///
/// For every move it forgets what the [`Recall`] drops from the view, samples
/// [`samples`](DeterminizedConfig::samples) full states with
/// [`HiddenInfo::determinize`], scores every legal move of each with
/// [`Searcher::score_moves`], and averages. Moves that are not legal in every sample are not
/// candidates (in a well-formed game the seat to move knows its own moves, so there are
/// none). Deliberate mistakes and opening variety are then applied to the averages, as the
/// [`Searcher`] applies them to its scores. The per-sample searcher keeps its transposition
/// table from move to move.
///
/// More than two seats are searched paranoid: see [`Searcher`].
pub struct DeterminizedSearcher<G: HiddenInfo, E> {
    searcher: Searcher<G, E>,
    config: DeterminizedConfig,
    rng: SplitMix64,
    /// Moves searched since the searcher was made: opening variety applies to the first few.
    searches: u32,
}

impl<G: HiddenInfo, E: HiddenInfoEvaluator<G>> DeterminizedSearcher<G, E> {
    /// Creates a searcher. The transposition table is allocated here, once.
    #[must_use]
    pub fn new(evaluator: E, config: DeterminizedConfig) -> Self {
        let sample = config.sample_config(&evaluator);
        DeterminizedSearcher {
            searcher: Searcher::new(evaluator, sample),
            rng: SplitMix64::new(seed_or_entropy(config.search.seed)),
            config,
            searches: 0,
        }
    }

    /// The configuration.
    #[must_use]
    pub fn config(&self) -> &DeterminizedConfig {
        &self.config
    }

    /// The evaluator.
    #[must_use]
    pub fn evaluator(&self) -> &E {
        self.searcher.evaluator()
    }

    /// Changes the configuration. As with [`Searcher::set_config`], the random generator is
    /// reseeded only when a different seed is given.
    pub fn set_config(&mut self, config: DeterminizedConfig) {
        if let Some(seed) = config.search.seed
            && config.search.seed != self.config.search.seed
        {
            self.rng = SplitMix64::new(seed);
        }
        let sample = config.sample_config(self.searcher.evaluator());
        self.searcher.set_config(sample);
        self.config = config;
    }

    /// Chooses a move for `viewer`, the seat to move, from its `view` alone.
    ///
    /// The search stops at the configured limits, or soon after `stop` becomes `true`. Either
    /// way it returns a move legal in every sample searched; at least one sample is drawn
    /// even when `stop` is already set.
    pub fn search(
        &mut self,
        game: &G,
        view: &G::View,
        viewer: PlayerId,
        stop: &AtomicBool,
    ) -> DeterminizedResult<G::Move> {
        let start = Instant::now();
        let deadline = self
            .config
            .search
            .limits
            .time
            .and_then(|t| start.checked_add(t));
        let remembered = self
            .searcher
            .evaluator()
            .forget(game, view, viewer, self.config.recall);
        let mut tallies: Vec<Tally<G::Move>> = Vec::new();
        let mut fallback: Option<G::Move> = None;
        let mut scored: u32 = 0;
        let mut drawn: u16 = 0;
        let mut nodes = 0;
        let mut depth = u8::MAX;
        for _ in 0..self.config.samples.max(1) {
            let out_of_time = deadline.is_some_and(|d| Instant::now() >= d);
            if drawn > 0 && (stop.load(std::sync::atomic::Ordering::Relaxed) || out_of_time) {
                break;
            }
            let sample = game.determinize(&remembered, viewer, &mut self.rng);
            drawn += 1;
            if fallback.is_none() {
                fallback = game.legal_moves(&sample).into_iter().next();
            }
            let (result, scores) = self.searcher.score_moves(game, &sample, stop);
            nodes += result.nodes;
            if scores.is_empty() {
                continue;
            }
            depth = depth.min(result.depth);
            scored += 1;
            for (mv, score) in scores {
                match tallies.iter_mut().find(|t| t.mv == mv) {
                    Some(tally) => {
                        tally.sum += expected(score);
                        tally.count += 1;
                    }
                    None => tallies.push(Tally {
                        mv,
                        sum: expected(score),
                        count: 1,
                    }),
                }
            }
        }

        // Only moves legal in every sample are candidates; if a malformed game gives none,
        // every scored move is.
        if tallies.iter().any(|t| t.count == scored) {
            tallies.retain(|t| t.count == scored);
        }
        // Stable: among equal averages the move the first sample ranked higher stays first.
        tallies.sort_by_key(|t| std::cmp::Reverse(t.average()));
        let pick = self.pick(&tallies);
        self.searches = self.searches.saturating_add(1);
        let to_score = |avg: i64| Score::try_from(avg).unwrap_or(0);
        let chosen = tallies.get(pick).or(tallies.first());
        DeterminizedResult {
            best_move: chosen.map(|t| t.mv.clone()).or(fallback),
            score: chosen.map_or(0, |t| to_score(t.average())),
            moves: tallies
                .iter()
                .map(|t| (t.mv.clone(), to_score(t.average())))
                .collect(),
            samples: drawn,
            depth: if scored == 0 { 0 } else { depth },
            nodes,
            elapsed: start.elapsed(),
        }
    }

    /// Chooses among the averaged moves, sorted best first: the best, or with the profile's
    /// chance a deliberate mistake, or in the first moves any move within the opening margin.
    /// A move that won in every sample is always played.
    fn pick(&mut self, tallies: &[Tally<G::Move>]) -> usize {
        let Some(best) = tallies.first().map(Tally::average) else {
            return 0;
        };
        if best >= CERTAIN_WIN {
            return 0;
        }
        let mistakes = self.config.search.mistakes;
        let opening = self.config.search.opening;
        let (top_n, margin, skip_best) =
            if mistakes.enabled() && roll(&mut self.rng, mistakes.chance) {
                (mistakes.top_n, mistakes.margin, true)
            } else if opening.enabled() && self.searches < u32::from(opening.moves) {
                (usize::MAX, opening.margin, false)
            } else {
                return 0;
            };
        let margin = i64::from(margin);
        let candidates = tallies
            .iter()
            .take(top_n)
            .enumerate()
            .take_while(|(i, t)| *i == 0 || t.average() > best - margin)
            .count();
        let first = usize::from(skip_best);
        if candidates <= first + usize::from(!skip_best) {
            return 0;
        }
        let count = u64::try_from(candidates - first).unwrap_or(1);
        first + usize::try_from(self.rng.next_u64() % count).unwrap_or(0)
    }
}

/// `seed`, or a seed from the operating system.
fn seed_or_entropy(seed: Option<u64>) -> u64 {
    seed.unwrap_or_else(|| {
        // Not a stable hash: only a source of per-process randomness for the seed.
        std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_game::{ShellEvaluator, ShellGame, ShellMove, ShellState};
    use crate::{MATE, MAX_EVAL};
    use tabletop_core::Game;

    fn config(samples: u16, seed: u64) -> DeterminizedConfig {
        DeterminizedConfig {
            samples,
            search: SearchConfig {
                limits: SearchLimits::depth(4),
                tt_bytes: 1 << 16,
                seed: Some(seed),
                ..SearchConfig::default()
            },
            recall: Recall::Perfect,
        }
    }

    fn choose(game: &ShellGame, state: &ShellState, config: DeterminizedConfig) -> ShellMove {
        let mut searcher = DeterminizedSearcher::new(ShellEvaluator, config);
        let viewer = game.current_player(state);
        let view = game.view(state, viewer);
        searcher
            .search(game, &view, viewer, &AtomicBool::new(false))
            .best_move
            .expect("a move")
    }

    #[test]
    fn a_hidden_coin_is_not_bet_on_but_a_shown_one_is() {
        let game = ShellGame::cups(4);
        for coin in 0..4 {
            let hidden = ShellState::new(coin, false);
            // A cheat would bet on the coin and win; from the view, every cup is a one in
            // four chance, so passing (a draw) is better.
            assert_eq!(choose(&game, &hidden, config(32, 9)), ShellMove::Pass);
            let shown = ShellState::new(coin, true);
            assert_eq!(choose(&game, &shown, config(32, 9)), ShellMove::Bet(coin));
        }
    }

    #[test]
    fn states_with_the_same_view_get_the_same_answer() {
        let game = ShellGame::cups(4);
        let run = |coin| {
            let state = ShellState::new(coin, false);
            let mut searcher = DeterminizedSearcher::new(ShellEvaluator, config(12, 3));
            let view = game.view(&state, PlayerId::FIRST);
            searcher.search(&game, &view, PlayerId::FIRST, &AtomicBool::new(false))
        };
        let first = run(0);
        for coin in 1..4 {
            assert_eq!(run(coin).moves, first.moves);
        }
        assert_eq!(first.samples, 12);
    }

    #[test]
    fn averages_are_the_share_of_samples_won() {
        let game = ShellGame::cups(4);
        let state = ShellState::new(2, false);
        let mut searcher = DeterminizedSearcher::new(ShellEvaluator, config(64, 5));
        let view = game.view(&state, PlayerId::FIRST);
        let result = searcher.search(&game, &view, PlayerId::FIRST, &AtomicBool::new(false));
        let bets: Vec<Score> = result
            .moves
            .iter()
            .filter(|(mv, _)| *mv != ShellMove::Pass)
            .map(|(_, s)| *s)
            .collect();
        assert_eq!(bets.len(), 4);
        let mean: i64 = bets.iter().map(|s| i64::from(*s)).sum::<i64>() / 4;
        // One win in four: (20,000 - 1) - 3 × (20,000 - 1), over 4, about -10,000.
        assert!((-10_500..=-9_500).contains(&mean), "{mean}");
    }

    #[test]
    fn a_stop_before_the_search_still_returns_a_legal_move() {
        let game = ShellGame::cups(3);
        let state = ShellState::new(1, false);
        let mut searcher = DeterminizedSearcher::new(ShellEvaluator, config(8, 1));
        let view = game.view(&state, PlayerId::FIRST);
        let result = searcher.search(&game, &view, PlayerId::FIRST, &AtomicBool::new(true));
        assert_eq!(result.samples, 1);
        let mv = result.best_move.expect("a move");
        assert!(game.is_legal(&state, &mv));
    }

    #[test]
    fn mistakes_vary_the_move_and_a_certain_win_is_always_played() {
        let game = ShellGame::cups(4);
        let sloppy = |seed| DeterminizedConfig {
            search: SearchConfig {
                mistakes: Mistakes {
                    chance: 1.0,
                    top_n: 5,
                    margin: 30_000,
                },
                ..config(8, seed).search
            },
            ..config(8, seed)
        };
        let hidden = ShellState::new(0, false);
        let moves: std::collections::HashSet<ShellMove> = (0..20)
            .map(|seed| choose(&game, &hidden, sloppy(seed)))
            .collect();
        assert!(moves.len() > 1, "{moves:?}");
        assert!(
            !moves.contains(&ShellMove::Pass),
            "a mistake is never the best move"
        );
        let shown = ShellState::new(3, true);
        for seed in 0..10 {
            assert_eq!(choose(&game, &shown, sloppy(seed)), ShellMove::Bet(3));
        }
    }

    #[test]
    fn recall_reaches_the_evaluator() {
        let game = ShellGame::cups(4);
        let state = ShellState::new(1, true);
        // The shell evaluator forgets that the coin was shown unless recall is perfect.
        let forgetful = DeterminizedConfig {
            recall: Recall::Last(0),
            ..config(32, 2)
        };
        assert_eq!(choose(&game, &state, forgetful), ShellMove::Pass);
        assert_eq!(choose(&game, &state, config(32, 2)), ShellMove::Bet(1));
    }

    #[test]
    fn forced_results_are_averaged_on_a_bounded_scale() {
        assert_eq!(expected(MATE - 1), DECISIVE - 1);
        assert_eq!(expected(-(MATE - 3)), -(DECISIVE - 3));
        assert_eq!(expected(250), 250);
        assert_eq!(expected(MAX_EVAL), HEURISTIC_LIMIT);
        assert_eq!(expected(-MAX_EVAL), -HEURISTIC_LIMIT);
    }

    #[test]
    fn the_sample_search_shares_out_the_time() {
        let mut c = config(10, 4);
        c.search.limits = SearchLimits {
            max_depth: Some(6),
            time: Some(Duration::from_millis(500)),
        };
        c.search.mistakes = Mistakes {
            chance: 0.5,
            top_n: 2,
            margin: 50,
        };
        let sample = c.sample_config(&ShellEvaluator);
        assert_eq!(sample.limits.time, Some(Duration::from_millis(50)));
        assert_eq!(sample.limits.max_depth, Some(6));
        assert!(!sample.mistakes.enabled());
        assert_ne!(sample.seed, c.search.seed);
        assert!(sample.turn_horizon, "replies are not searched by default");
        // A game may cap the depth of a sample and search the replies.
        let capped = c.sample_config(&Shallow);
        assert_eq!(capped.limits.max_depth, Some(1));
        assert!(!capped.turn_horizon);
        c.search.limits.max_depth = None;
        assert_eq!(c.sample_config(&Shallow).limits.max_depth, Some(1));
        assert_eq!(c.sample_config(&ShellEvaluator).limits.max_depth, None);
    }

    /// A shell evaluator that searches one ply per sample, replies included.
    struct Shallow;

    impl Evaluator<ShellGame> for Shallow {
        fn evaluate(&self, _: &ShellGame, _: &ShellState) -> Score {
            0
        }
    }

    impl HiddenInfoEvaluator<ShellGame> for Shallow {
        fn sample_depth(&self) -> Option<u8> {
            Some(1)
        }

        fn searches_replies(&self) -> bool {
            true
        }
    }
}
