//! [`Searcher`]: iterative-deepening negamax with alpha-beta pruning and a transposition table.

use std::cmp::Reverse;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use tabletop_core::{Game, Outcome, PlayerId, SplitMix64};

use crate::eval::INFINITY;
use crate::tt::{Bound, TranspositionTable};
use crate::{Evaluator, MATE, MATE_BOUND, MAX_EVAL, Score, is_mate_score, mate_distance};

/// The deepest search the AI ever runs, in plies.
pub const MAX_DEPTH: u8 = 64;

/// How many nodes pass between two clock reads.
const CLOCK_INTERVAL: u64 = 256;

/// The deepest ply the search ever reaches, extensions and quiescence included.
const MAX_PLY: u8 = 200;

/// Slots in the history table (a power of two).
const HISTORY_SLOTS: usize = 1 << 13;

/// The largest history value, below the two killer tie-breaks.
const HISTORY_MAX: u32 = u32::MAX - 2;

/// Late-move reductions apply from this remaining depth on, and from this move on (counted
/// from 0).
const REDUCTION_MIN_DEPTH: u8 = 3;
const REDUCTION_MIN_INDEX: usize = 3;

/// The generic search improvements, each on by default. A game opts into quiescence, early
/// stand-pat, extensions, null-move pruning and late-move reductions through its
/// [`Evaluator`]; these switches exist so tests
/// and benchmarks can compare the search with and without each one.
///
/// Fields may be added: build one from [`SearchFeatures::ALL`] or [`SearchFeatures::NONE`] with `..`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SearchFeatures {
    /// A quiescence search at the horizon (needs [`Evaluator::uses_quiescence`]).
    pub quiescence: bool,
    /// One extra ply after a move into a forcing position ([`Evaluator::is_forcing`]).
    pub extensions: bool,
    /// Two killer moves per ply: quiet moves that caused a cutoff, tried early in siblings.
    pub killers: bool,
    /// The history heuristic: quiet moves that caused cutoffs anywhere are tried earlier.
    pub history: bool,
    /// Null-move pruning (needs [`Evaluator::null_move`]).
    pub null_move: bool,
    /// Standing pat before generating moves (needs [`Evaluator::stands_pat_early`]).
    pub early_stand_pat: bool,
    /// Late-move reductions (needs [`Evaluator::reduces_late_moves`]).
    pub late_move_reductions: bool,
}

impl SearchFeatures {
    /// Every improvement on (the default).
    pub const ALL: SearchFeatures = SearchFeatures {
        quiescence: true,
        extensions: true,
        killers: true,
        history: true,
        null_move: true,
        early_stand_pat: true,
        late_move_reductions: true,
    };

    /// The plain alpha-beta search.
    pub const NONE: SearchFeatures = SearchFeatures {
        quiescence: false,
        extensions: false,
        killers: false,
        history: false,
        null_move: false,
        early_stand_pat: false,
        late_move_reductions: false,
    };
}

impl Default for SearchFeatures {
    fn default() -> Self {
        Self::ALL
    }
}

/// A 64-bit FNV-1a `Hasher`, used only to place moves in the history table. Moves hash
/// through `#[derive(Hash)]`, which is fixed for one build: ordering, and so seeded search
/// results, repeat exactly. Nothing outside one process ever sees these values.
struct MoveHasher(u64);

impl Hasher for MoveHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// The history-table slot of `mv`.
fn history_slot<M: Hash>(mv: &M) -> usize {
    let mut hasher = MoveHasher(0xCBF2_9CE4_8422_2325);
    mv.hash(&mut hasher);
    (hasher.finish() as usize) & (HISTORY_SLOTS - 1)
}

/// When to stop searching: at a maximum depth, after a time budget, or at whichever comes
/// first when both are set. With neither, the search runs to [`MAX_DEPTH`] or until cancelled.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SearchLimits {
    /// The deepest iteration to run, in plies.
    pub max_depth: Option<u8>,
    /// The wall-clock budget for one search.
    pub time: Option<Duration>,
}

impl SearchLimits {
    /// Searches exactly to `depth` plies (unless cancelled).
    #[must_use]
    pub const fn depth(depth: u8) -> Self {
        SearchLimits {
            max_depth: Some(depth),
            time: None,
        }
    }

    /// Searches as deep as `time` allows.
    #[must_use]
    pub const fn time(time: Duration) -> Self {
        SearchLimits {
            max_depth: None,
            time: Some(time),
        }
    }

    /// The deepest iteration to run, between 1 and [`MAX_DEPTH`].
    #[must_use]
    pub fn effective_depth(&self) -> u8 {
        self.max_depth.unwrap_or(MAX_DEPTH).clamp(1, MAX_DEPTH)
    }
}

/// Deliberate mistakes for weaker opponents: on a turn, with probability `chance`, play one of
/// the other `top_n` best moves whose score is within `margin` of the best, instead of the
/// best.
///
/// Only moves the search rates as nearly as good are candidates, so the AI makes plausible,
/// human-looking mistakes rather than random moves. A forced win is always played straight.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Mistakes {
    /// The chance of a mistake on a turn, from 0.0 to 1.0.
    pub chance: f32,
    /// How many of the best moves (the best included) a mistake may choose from. 0 or 1 turns
    /// mistakes off.
    pub top_n: usize,
    /// How far below the best score a mistake may be, in evaluation units.
    pub margin: Score,
}

impl Mistakes {
    /// Always play the best move.
    pub const NONE: Mistakes = Mistakes {
        chance: 0.0,
        top_n: 1,
        margin: 0,
    };

    /// Whether mistakes can happen at all.
    #[must_use]
    pub fn enabled(self) -> bool {
        self.chance > 0.0 && self.top_n > 1 && self.margin > 0
    }
}

/// Opening variety: for the searcher's first `moves` searches, play a random move among those
/// within `margin` of the best, so that games do not repeat.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Opening {
    /// How many of the searcher's first searches use it.
    pub moves: u8,
    /// How far below the best score a candidate may be, in evaluation units.
    pub margin: Score,
}

impl Opening {
    /// No opening variety.
    pub const NONE: Opening = Opening {
        moves: 0,
        margin: 0,
    };

    /// Whether opening variety can happen at all.
    #[must_use]
    pub fn enabled(self) -> bool {
        self.moves > 0 && self.margin > 0
    }
}

/// Everything that configures a [`Searcher`].
///
/// Fields may be added: build one from [`SearchConfig::default`] with `..`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SearchConfig {
    /// When to stop.
    pub limits: SearchLimits,
    /// Deliberate mistakes.
    pub mistakes: Mistakes,
    /// Randomness in the first moves.
    pub opening: Opening,
    /// The amplitude of evaluation noise: every evaluated position's score moves by a
    /// pseudo-random amount in `-noise..=noise`. The amount depends only on the position and
    /// the searcher's seed, so a searcher misjudges a position the same way every time it sees
    /// it, and the transposition table stays consistent. 0 turns it off.
    pub noise: Score,
    /// How much the AI dislikes draws, in evaluation units. A draw scores `-contempt` for the
    /// AI and `+contempt` for its opponent; 0 scores every draw as 0.
    pub contempt: Score,
    /// The memory of the transposition table, in bytes.
    pub tt_bytes: usize,
    /// Which search improvements run.
    pub features: SearchFeatures,
    /// The seed of every random choice (mistakes, opening variety and noise). `None` seeds
    /// from the operating system, so that games differ; tests set a seed to make every
    /// choice repeatable.
    pub seed: Option<u64>,
    /// Whether the search stops where the turn passes to another player: such a position
    /// is scored by the evaluator as it stands (or as finished), and only the searching
    /// player's own moves, extra turns included, are searched. The determinized search
    /// turns it on unless the game asks otherwise: in a sampled state the
    /// other players would reply as if they could see every hidden card. `false` (the
    /// default) searches every player's moves.
    pub turn_horizon: bool,
}

impl Default for SearchConfig {
    /// Up to 12 plies or 1 second, always the best move, 16 MiB of table.
    fn default() -> Self {
        SearchConfig {
            limits: SearchLimits {
                max_depth: Some(12),
                time: Some(Duration::from_secs(1)),
            },
            mistakes: Mistakes::NONE,
            opening: Opening::NONE,
            noise: 0,
            contempt: 0,
            tt_bytes: 16 << 20,
            features: SearchFeatures::ALL,
            seed: None,
            turn_horizon: false,
        }
    }
}

/// What a search found.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct SearchResult<M> {
    /// The move to play: always one of the legal moves of the searched position. `None` only
    /// when the position has no legal move (the game is over).
    pub best_move: Option<M>,
    /// The score of the best move from the mover's point of view (see [`Score`]).
    pub score: Score,
    /// The depth of the deepest completed iteration. 0 when the move was forced or the search
    /// was stopped before its first iteration finished.
    pub depth: u8,
    /// The number of positions visited.
    pub nodes: u64,
    /// The wall-clock time the search took.
    pub elapsed: Duration,
}

/// What [`Searcher::score_moves`] returns: the search's result, and every legal move with
/// its score, best first.
pub type ScoredMoves<M> = (SearchResult<M>, Vec<(M, Score)>);

/// A root move and its scores.
struct RootMove<M> {
    mv: M,
    /// The score from the last completed iteration (an ordering key before the first one).
    score: Score,
    /// The score from the iteration in progress.
    new_score: Score,
}

/// A generic game-playing search: negamax with alpha-beta pruning, iterative deepening and a
/// transposition table.
///
/// A searcher owns its transposition table, which is reused from one search to the next, so
/// keep one searcher per AI seat. It never allocates while a search runs, apart from the
/// game's own `apply`.
///
/// With two seats the players are opponents; with more, the search is paranoid: every other
/// seat is assumed to play against the player it searches for, and positions are scored from
/// that player's side with [`Evaluator::evaluate_for`]. A game in which a
/// player moves several times in a row is handled: the search only negates the score when the
/// side to move changes.
///
/// To let the computer play in a [`GameSession`](tabletop_core::GameSession), use
/// [`AiPlayer`](crate::AiPlayer), which runs a searcher on its own thread.
///
/// # Example
///
/// `Nim` and its evaluator are those of the [front page](crate#example).
///
/// ```
/// # mod nim { include!(concat!(env!("CARGO_MANIFEST_DIR"), "/doc/nim.rs")); }
/// # use nim::{Nim, NimRules, Pile};
/// # struct NimEvaluator;
/// # impl tabletop_ai::Evaluator<Nim> for NimEvaluator {
/// #     fn evaluate(&self, _: &Nim, pile: &Pile) -> tabletop_ai::Score {
/// #         if pile.sticks % 4 == 0 { -100 } else { 100 }
/// #     }
/// # }
/// use std::sync::atomic::AtomicBool;
///
/// use tabletop_ai::{SearchConfig, SearchLimits, Searcher, is_mate_score, mate_distance};
/// use tabletop_core::Game;
///
/// let nim = Nim::new(NimRules { sticks: 6 })?;
/// let config = SearchConfig {
///     limits: SearchLimits::depth(8),
///     ..SearchConfig::default()
/// };
/// let mut searcher = Searcher::new(NimEvaluator, config);
///
/// // Another thread may set the flag to end the search early.
/// let stop = AtomicBool::new(false);
/// let result = searcher.search(&nim, &nim.initial_state(), &stop);
///
/// // Leave four. The other player takes some, and we take the rest: a win in three moves.
/// assert_eq!(result.best_move, Some(2));
/// assert!(is_mate_score(result.score));
/// assert_eq!(mate_distance(result.score), Some(3));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Searcher<G: Game, E> {
    evaluator: E,
    config: SearchConfig,
    tt: TranspositionTable<G::Move>,
    rng: SplitMix64,
    /// Mixed into position hashes to make the evaluation noise of this searcher.
    noise_salt: u64,
    /// Searches run since the searcher was made or cleared: opening variety applies to the
    /// first few.
    searches: u32,
    /// One move buffer per ply, reused by every search.
    move_buffers: Vec<Vec<G::Move>>,
    /// One move-ordering buffer per ply.
    order_buffers: Vec<Vec<i64>>,
    /// Two killer moves per ply.
    killers: Vec<[Option<G::Move>; 2]>,
    /// Cutoff counts of quiet moves, by [`history_slot`].
    history: Vec<u32>,
    /// The player the last search was run for: draws are scored from its side.
    root_player: Option<PlayerId>,
}

impl<G: Game, E: Evaluator<G>> Searcher<G, E> {
    /// Creates a searcher. The transposition table is allocated here, once.
    #[must_use]
    pub fn new(evaluator: E, config: SearchConfig) -> Self {
        let seed = config.seed.unwrap_or_else(|| {
            // Not a stable hash: only a source of per-process randomness for the seed.
            std::collections::hash_map::RandomState::new()
                .build_hasher()
                .finish()
        });
        let mut rng = SplitMix64::new(seed);
        let noise_salt = rng.next_u64();
        Searcher {
            evaluator,
            config,
            tt: TranspositionTable::with_bytes(config.tt_bytes),
            rng,
            noise_salt,
            searches: 0,
            move_buffers: Vec::new(),
            order_buffers: Vec::new(),
            killers: Vec::new(),
            history: vec![0; HISTORY_SLOTS],
            root_player: None,
        }
    }

    /// The configuration.
    #[must_use]
    pub fn config(&self) -> &SearchConfig {
        &self.config
    }

    /// The evaluator.
    #[must_use]
    pub fn evaluator(&self) -> &E {
        &self.evaluator
    }

    /// Changes the configuration. The transposition table is reallocated only if its size
    /// changes, and the random generator is reseeded only if a different seed is given, so
    /// that reapplying the same configuration before every move does not replay the same
    /// random choices.
    pub fn set_config(&mut self, config: SearchConfig) {
        if config.tt_bytes != self.config.tt_bytes {
            self.tt = TranspositionTable::with_bytes(config.tt_bytes);
        }
        if let Some(seed) = config.seed
            && config.seed != self.config.seed
        {
            self.rng = SplitMix64::new(seed);
            self.noise_salt = self.rng.next_u64();
        }
        if config.noise != self.config.noise || config.turn_horizon != self.config.turn_horizon {
            // Scores in the table would not match the new noise or horizon.
            self.tt.clear();
        }
        self.config = config;
    }

    /// Forgets everything learnt by earlier searches. Searches are then independent of each
    /// other, which benchmarks and tests need.
    pub fn clear(&mut self) {
        self.tt.clear();
        self.history.fill(0);
        self.root_player = None;
        self.searches = 0;
    }

    /// Searches `state` and returns the best move found.
    ///
    /// The search stops at the configured limits, or soon after `stop` becomes `true`. Either
    /// way it returns the best move found so far, which is always legal. A position with
    /// exactly one legal move returns at once without searching.
    pub fn search(
        &mut self,
        game: &G,
        state: &G::State,
        stop: &AtomicBool,
    ) -> SearchResult<G::Move> {
        let choice = self.roll_choice();
        self.searches = self.searches.saturating_add(1);
        self.run(game, state, stop, choice).0
    }

    /// Searches `state` and scores **every** legal move, not just the best one, from the
    /// point of view of the player to move: each move is searched with a full window, so its
    /// score is exact at the depth reached. Determinized search averages these scores over
    /// sampled states.
    ///
    /// The scores come from the deepest completed iteration, best first; the result is that
    /// of [`search`](Searcher::search) without deliberate mistakes or opening variety (they
    /// are left to the caller, and this search does not count towards the opening moves).
    /// The list is empty when the game is over or the search was stopped before its first
    /// iteration finished; a single legal move gets the score
    /// [`search`](Searcher::search) gives a forced move.
    pub fn score_moves(
        &mut self,
        game: &G,
        state: &G::State,
        stop: &AtomicBool,
    ) -> ScoredMoves<G::Move> {
        self.run(game, state, stop, Choice::All)
    }

    /// One search of `state` that chooses its root move by `choice`.
    fn run(
        &mut self,
        game: &G,
        state: &G::State,
        stop: &AtomicBool,
        choice: Choice,
    ) -> ScoredMoves<G::Move> {
        let start = Instant::now();
        let me = game.current_player(state);
        let paranoid = game.player_count() > 2;
        if (self.config.contempt != 0 || paranoid) && self.root_player.is_some_and(|p| p != me) {
            // Draw scores in the table were from the other side's point of view, and so is
            // every score of a paranoid search.
            self.tt.clear();
        }
        self.root_player = Some(me);
        self.tt.new_search();
        // Killers belong to the plies of one search; history fades from search to search.
        self.killers.iter_mut().for_each(|k| *k = [None, None]);
        self.history.iter_mut().for_each(|h| *h >>= 1);
        let features = self.config.features;
        let quiescence = features.quiescence && self.evaluator.uses_quiescence();
        let early_stand_pat = features.early_stand_pat && self.evaluator.stands_pat_early();
        let reductions = features.late_move_reductions && self.evaluator.reduces_late_moves();

        let deadline = self.config.limits.time.and_then(|t| start.checked_add(t));
        let mut run = Run {
            searcher: self,
            game,
            stop,
            deadline,
            nodes: 0,
            aborted: false,
            root_player: me,
            paranoid,
            choice,
            features,
            quiescence,
            early_stand_pat,
            reductions,
            iteration_depth: 0,
            root_scores: Vec::new(),
        };
        let (best_move, score, depth) = run.iterate(state);
        let nodes = run.nodes;
        let root_scores = std::mem::take(&mut run.root_scores);
        let result = SearchResult {
            best_move,
            score,
            depth,
            nodes,
            elapsed: start.elapsed(),
        };
        (result, root_scores)
    }
}

impl<G: Game, E> Searcher<G, E> {
    /// Decides, before searching, whether this move is an opening-variety move, a deliberate
    /// mistake or the best move. Deciding first lets a best-move search keep its full
    /// alpha-beta window.
    fn roll_choice(&mut self) -> Choice {
        let opening = self.config.opening;
        let mistakes = self.config.mistakes;
        if mistakes.enabled() && roll(&mut self.rng, mistakes.chance) {
            return Choice::Mistake {
                top_n: mistakes.top_n,
                margin: mistakes.margin,
            };
        }
        if opening.enabled() && self.searches < u32::from(opening.moves) {
            return Choice::Opening {
                margin: opening.margin,
            };
        }
        Choice::Best
    }
}

/// `true` with probability `chance` (0.0 to 1.0).
pub(crate) fn roll(rng: &mut SplitMix64, chance: f32) -> bool {
    // 24 random bits are as many as an f32 holds exactly.
    let sample = (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
    sample < chance
}

/// The noise added to the evaluation of the position with hash `key`, in `-amplitude..=amplitude`.
fn noise(key: u64, salt: u64, amplitude: Score) -> Score {
    if amplitude <= 0 {
        return 0;
    }
    let span = u64::from(amplitude.unsigned_abs()) * 2 + 1;
    let r = SplitMix64::new(key ^ salt).next_u64() % span;
    Score::try_from(r).unwrap_or(0) - amplitude
}

/// How the root move is chosen in one search.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Choice {
    /// The best move.
    Best,
    /// A deliberate mistake: another of the `top_n` best moves within `margin` of the best.
    Mistake {
        /// How many of the best moves are candidates, the best included.
        top_n: usize,
        /// How much worse a candidate may be.
        margin: Score,
    },
    /// Any move within `margin` of the best.
    Opening {
        /// How much worse a candidate may be.
        margin: Score,
    },
    /// The best move, with every root move scored exactly
    /// ([`Searcher::score_moves`]).
    All,
}

impl Choice {
    /// How far below the best score the root search must score moves exactly.
    fn margin(self) -> Score {
        match self {
            Choice::Best => 0,
            Choice::Mistake { margin, .. } | Choice::Opening { margin } => margin,
            Choice::All => INFINITY,
        }
    }
}

/// How many plies less deeply the move at `index` (in search order, from 0) is first searched
/// with `depth` left: more for later moves and deeper nodes, growing slowly with both.
fn late_move_reduction(depth: u8, index: usize) -> u8 {
    if depth < REDUCTION_MIN_DEPTH || index < REDUCTION_MIN_INDEX {
        return 0;
    }
    // The conversion rounds down, and saturates far above any real depth.
    (f32::from(depth).ln() * (index as f32).ln() / 2.0) as u8
}

/// Converts a score relative to the root into one relative to the node at `ply`, for storage.
fn score_to_tt(score: Score, ply: u8) -> Score {
    if score > MATE_BOUND {
        score + Score::from(ply)
    } else if score < -MATE_BOUND {
        score - Score::from(ply)
    } else {
        score
    }
}

/// The inverse of [`score_to_tt`].
fn score_from_tt(score: Score, ply: u8) -> Score {
    if score > MATE_BOUND {
        score - Score::from(ply)
    } else if score < -MATE_BOUND {
        score + Score::from(ply)
    } else {
        score
    }
}

/// The state of one search in progress.
struct Run<'a, G: Game, E> {
    searcher: &'a mut Searcher<G, E>,
    game: &'a G,
    stop: &'a AtomicBool,
    deadline: Option<Instant>,
    nodes: u64,
    aborted: bool,
    root_player: PlayerId,
    /// Whether the game has more than two seats: the search is then paranoid, every other
    /// seat playing against the root player.
    paranoid: bool,
    choice: Choice,
    features: SearchFeatures,
    /// Whether the horizon runs a quiescence search.
    quiescence: bool,
    /// Whether the quiescence search may stand pat before generating moves.
    early_stand_pat: bool,
    /// Whether late moves are searched less deeply.
    reductions: bool,
    /// The depth of the iteration in progress (extensions stop at twice this many plies).
    iteration_depth: u8,
    /// With [`Choice::All`]: every root move and its score from the deepest completed
    /// iteration, best first.
    root_scores: Vec<(G::Move, Score)>,
}

impl<G: Game, E: Evaluator<G>> Run<'_, G, E> {
    /// Iterative deepening from the root. Returns the move, its score and the completed depth.
    fn iterate(&mut self, state: &G::State) -> (Option<G::Move>, Score, u8) {
        let game = self.game;
        let mut legal = Vec::new();
        game.generate_moves(state, &mut legal);
        if legal.is_empty() {
            let score = game
                .outcome(state)
                .map_or(0, |outcome| self.terminal_score(state, &outcome, 0));
            return (None, score, 0);
        }
        if legal.len() == 1 {
            let score = legal
                .first()
                .map_or(0, |mv| self.forced_move_score(state, mv));
            if self.choice == Choice::All {
                self.root_scores = legal.iter().map(|mv| (mv.clone(), score)).collect();
            }
            return (legal.pop(), score, 0);
        }

        let key = game.state_hash(state);
        let tt_move = self
            .searcher
            .tt
            .probe(key)
            .and_then(|entry| entry.best_move.clone());
        let mut root: Vec<RootMove<G::Move>> = legal
            .into_iter()
            .map(|mv| {
                let order = if tt_move.as_ref() == Some(&mv) {
                    Score::MAX
                } else {
                    self.searcher.evaluator.move_order_score(game, state, &mv)
                };
                RootMove {
                    mv,
                    score: order,
                    new_score: -INFINITY,
                }
            })
            .collect();
        root.sort_by_key(|r| Reverse(r.score));

        let max_depth = self.searcher.config.limits.effective_depth();
        let mut completed: Option<(u8, Score)> = None;
        // A better move found by an iteration that was stopped part-way.
        let mut interrupted_best: Option<(usize, Score)> = None;
        let start = Instant::now();
        for depth in 1..=max_depth {
            self.iteration_depth = depth;
            let partial = self.search_root(state, &mut root, depth);
            if self.aborted {
                interrupted_best = partial.filter(|&(index, _)| index != 0);
                break;
            }
            for r in &mut root {
                r.score = r.new_score;
            }
            // Stable: among equal scores the earlier (previously better) move stays first.
            root.sort_by_key(|r| Reverse(r.score));
            let best = root.first().map_or(0, |r| r.score);
            completed = Some((depth, best));
            if let Some(r) = root.first() {
                self.searcher
                    .tt
                    .store(key, Some(r.mv.clone()), best, depth, Bound::Exact);
            }
            // A forced result within this depth cannot be improved by searching deeper: a
            // faster win (or slower loss) would have been seen already. A mate score that
            // lies beyond this depth came from the transposition table, and a faster one may
            // still be found, so the search goes on.
            // When every move is scored, every move's result must be settled.
            let settled =
                |score: Score| mate_distance(score).is_some_and(|plies| plies <= u32::from(depth));
            if settled(best)
                && (self.choice != Choice::All || root.iter().all(|r| settled(r.score)))
            {
                break;
            }
            // The next iteration takes several times longer than this one: don't start it
            // if it could not finish.
            if let Some(time) = self.searcher.config.limits.time
                && start.elapsed() * 2 > time
            {
                break;
            }
        }

        let depth = completed.map_or(0, |(d, _)| d);
        if self.choice == Choice::All && completed.is_some() {
            self.root_scores = root.iter().map(|r| (r.mv.clone(), r.score)).collect();
        }
        if let Some((index, score)) = interrupted_best {
            let mv = root.get(index).map(|r| r.mv.clone());
            return (mv, score, depth);
        }
        let Some((_, best)) = completed else {
            // Stopped before the first iteration finished: the best-ordered move.
            return (root.first().map(|r| r.mv.clone()), 0, 0);
        };
        let index = self.pick_with_variety(&root, best);
        let mv = root.get(index).or(root.first()).map(|r| r.mv.clone());
        let score = root.get(index).map_or(best, |r| r.score);
        (mv, score, depth)
    }

    /// A quick score for the only legal move, without searching: exact if it ends the game,
    /// otherwise the static evaluation of the position after it.
    fn forced_move_score(&self, state: &G::State, mv: &G::Move) -> Score {
        let game = self.game;
        let child = game.apply(state, mv);
        let same_player = self.same_side(game.current_player(&child), game.current_player(state));
        let child_score = match game.outcome(&child) {
            Some(outcome) => self.terminal_score(&child, &outcome, 1),
            None => self
                .searcher
                .evaluator
                .evaluate(game, &child)
                .clamp(-MAX_EVAL, MAX_EVAL),
        };
        if same_player {
            child_score
        } else {
            -child_score
        }
    }

    /// Chooses among the moves of a completed iteration, sorted best first.
    fn pick_with_variety(&mut self, root: &[RootMove<G::Move>], best: Score) -> usize {
        if is_mate_score(best) {
            return 0;
        }
        let (top_n, margin, skip_best) = match self.choice {
            Choice::Best | Choice::All => return 0,
            Choice::Mistake { top_n, margin } => (top_n, margin, true),
            Choice::Opening { margin } => (usize::MAX, margin, false),
        };
        let candidates = root
            .iter()
            .take(top_n)
            .enumerate()
            .take_while(|(i, r)| *i == 0 || r.score > best - margin)
            .count();
        let first = usize::from(skip_best);
        if candidates <= first + usize::from(!skip_best) {
            return 0;
        }
        let count = u64::try_from(candidates - first).unwrap_or(1);
        first + usize::try_from(self.searcher.rng.next_u64() % count).unwrap_or(0)
    }

    /// Searches every root move to `depth`. Returns the best move searched completely in this
    /// iteration (all of them unless the search was stopped).
    ///
    /// When this move may be a mistake or an opening-variety move, every move is searched with
    /// a window lowered by the margin, so the moves within the margin of the best get exact
    /// scores to choose from.
    fn search_root(
        &mut self,
        state: &G::State,
        root: &mut [RootMove<G::Move>],
        depth: u8,
    ) -> Option<(usize, Score)> {
        let margin = self.choice.margin();
        let me = self.game.current_player(state);
        let mut best: Option<(usize, Score)> = None;
        for (index, r) in root.iter_mut().enumerate() {
            let alpha = best.map_or(-INFINITY, |(_, b)| (b - margin).max(-INFINITY));
            let child = self.game.apply(state, &r.mv);
            let child_depth = self.child_depth(&child, depth, 0);
            let score = self.child_score(&child, me, child_depth, 1, alpha, INFINITY, true);
            if self.aborted {
                break;
            }
            r.new_score = score;
            if best.is_none_or(|(_, b)| score > b) {
                best = Some((index, score));
            }
        }
        best
    }

    /// Whether the search stops at `state` because the turn has passed from the root player
    /// ([`SearchConfig::turn_horizon`]).
    fn beyond_turn(&self, state: &G::State) -> bool {
        self.searcher.config.turn_horizon && self.game.current_player(state) != self.root_player
    }

    /// Whether `a` and `b` play on the same side: the same player, or in a paranoid search
    /// (more than two seats), both the root player or both among its opponents. The score is
    /// negated only when the side changes. With two seats this is `a == b`.
    fn same_side(&self, a: PlayerId, b: PlayerId) -> bool {
        if self.paranoid {
            (a == self.root_player) == (b == self.root_player)
        } else {
            a == b
        }
    }

    /// The score of `child` from the point of view of `parent_player`. `allow_null` is false
    /// right after a null move, so two passes never follow each other.
    #[allow(clippy::too_many_arguments)]
    fn child_score(
        &mut self,
        child: &G::State,
        parent_player: PlayerId,
        depth: u8,
        ply: u8,
        alpha: Score,
        beta: Score,
        allow_null: bool,
    ) -> Score {
        if self.same_side(self.game.current_player(child), parent_player) {
            self.negamax(child, depth, ply, alpha, beta, allow_null)
        } else {
            -self.negamax(child, depth, ply, -beta, -alpha, allow_null)
        }
    }

    /// The score of a `child` that is not the first one searched, when late moves are reduced.
    /// It is expected to be no better than `alpha`, which a null window proves cheaply, first
    /// with `reduction` plies less; only a move that beats `alpha` is searched in full.
    #[allow(clippy::too_many_arguments)]
    fn late_move_score(
        &mut self,
        child: &G::State,
        parent_player: PlayerId,
        depth: u8,
        reduction: u8,
        ply: u8,
        alpha: Score,
        beta: Score,
    ) -> Score {
        // At least one ply stays, so that a move is never judged by quiescence alone.
        let reduced = depth.saturating_sub(reduction).max(depth.min(1));
        let bound = alpha + 1;
        let mut score = self.child_score(child, parent_player, reduced, ply, alpha, bound, true);
        if !self.aborted && score > alpha && reduced < depth {
            score = self.child_score(child, parent_player, depth, ply, alpha, bound, true);
        }
        if !self.aborted && score > alpha && score < beta {
            score = self.child_score(child, parent_player, depth, ply, alpha, beta, true);
        }
        score
    }

    /// The quiescence score of `child` from the point of view of `parent_player`.
    fn quiescence_child(
        &mut self,
        child: &G::State,
        parent_player: PlayerId,
        ply: u8,
        alpha: Score,
        beta: Score,
    ) -> Score {
        if self.same_side(self.game.current_player(child), parent_player) {
            self.quiesce(child, ply, alpha, beta)
        } else {
            -self.quiesce(child, ply, -beta, -alpha)
        }
    }

    /// The remaining depth for `child`, reached from a node with `depth` left at `ply`: one
    /// less, or the same when the child is forcing and extensions are still allowed.
    fn child_depth(&self, child: &G::State, depth: u8, ply: u8) -> u8 {
        let base = depth.saturating_sub(1);
        if self.features.extensions
            && u16::from(ply) < 2 * u16::from(self.iteration_depth)
            && ply < MAX_PLY - 1
            && self.searcher.evaluator.is_forcing(self.game, child)
        {
            base + 1
        } else {
            base
        }
    }

    /// The static evaluation of `state` with this searcher's noise, clamped below the mate
    /// range.
    fn static_eval(&self, state: &G::State) -> Score {
        let game = self.game;
        let amplitude = self.searcher.config.noise;
        let mut score = if self.paranoid {
            // The root player's standing, from the side to move.
            let root = self
                .searcher
                .evaluator
                .evaluate_for(game, state, self.root_player);
            if game.current_player(state) == self.root_player {
                root
            } else {
                root.saturating_neg()
            }
        } else {
            self.searcher.evaluator.evaluate(game, state)
        };
        if amplitude > 0 {
            let key = game.state_hash(state).0;
            score = score.saturating_add(noise(key, self.searcher.noise_salt, amplitude));
        }
        score.clamp(-MAX_EVAL, MAX_EVAL)
    }

    /// The ordering key of `mv` at `ply`: the TT move first, then the evaluator's
    /// [`move_order_score`](Evaluator::move_order_score); among equal scores, the killer moves
    /// and then the moves with the best history.
    fn order_key(&self, state: &G::State, mv: &G::Move, tt_move: Option<&G::Move>, ply: u8) -> i64 {
        if tt_move == Some(mv) {
            return i64::MAX;
        }
        let base = i64::from(
            self.searcher
                .evaluator
                .move_order_score(self.game, state, mv),
        ) << 32;
        let killers = self.searcher.killers.get(usize::from(ply));
        let tie = match killers {
            Some([Some(k), _]) if self.features.killers && k == mv => u32::MAX,
            Some([_, Some(k)]) if self.features.killers && k == mv => u32::MAX - 1,
            _ if self.features.history => self.searcher.history[history_slot(mv)],
            _ => 0,
        };
        base + i64::from(tie)
    }

    /// Whether `mv` counts as noisy for ordering and quiescence.
    fn is_noisy(&self, state: &G::State, mv: &G::Move) -> bool {
        self.quiescence && self.searcher.evaluator.is_noisy(self.game, state, mv)
    }

    /// Remembers a quiet move that caused a cutoff at `ply` with `depth` left.
    fn record_cutoff(&mut self, state: &G::State, mv: &G::Move, ply: u8, depth: u8) {
        if self.is_noisy(state, mv) {
            return;
        }
        if self.features.killers {
            let slot = usize::from(ply);
            if self.searcher.killers.len() <= slot {
                self.searcher.killers.resize_with(slot + 1, || [None, None]);
            }
            let killers = &mut self.searcher.killers[slot];
            if killers[0].as_ref() != Some(mv) {
                killers[1] = killers[0].take();
                killers[0] = Some(mv.clone());
            }
        }
        if self.features.history {
            let bonus = u32::from(depth) * u32::from(depth);
            let h = &mut self.searcher.history[history_slot(mv)];
            *h = h.saturating_add(bonus).min(HISTORY_MAX);
        }
    }

    /// Takes this ply's move and ordering buffers (put them back with
    /// [`return_buffers`](Self::return_buffers)).
    fn take_buffers(&mut self, ply: u8) -> (Vec<G::Move>, Vec<i64>) {
        let slot = usize::from(ply);
        if self.searcher.move_buffers.len() <= slot {
            self.searcher.move_buffers.resize_with(slot + 1, Vec::new);
            self.searcher.order_buffers.resize_with(slot + 1, Vec::new);
        }
        let mut moves = std::mem::take(&mut self.searcher.move_buffers[slot]);
        let mut order = std::mem::take(&mut self.searcher.order_buffers[slot]);
        moves.clear();
        order.clear();
        (moves, order)
    }

    fn return_buffers(&mut self, ply: u8, moves: Vec<G::Move>, order: Vec<i64>) {
        let slot = usize::from(ply);
        self.searcher.move_buffers[slot] = moves;
        self.searcher.order_buffers[slot] = order;
    }

    /// Moves the best remaining move (by `order`) to position `i`: one selection-sort step.
    fn select(moves: &mut [G::Move], order: &mut [i64], i: usize) {
        let mut pick = i;
        for j in i + 1..order.len() {
            if order[j] > order[pick] {
                pick = j;
            }
        }
        moves.swap(i, pick);
        order.swap(i, pick);
    }

    /// The quiescence search: noisy moves only, with stand-pat, until the position is quiet.
    /// A forcing position is answered with every move; when every move is noisy the side to
    /// move may not stand pat either.
    fn quiesce(&mut self, state: &G::State, ply: u8, mut alpha: Score, beta: Score) -> Score {
        self.nodes += 1;
        if self.should_stop() {
            return 0;
        }
        let game = self.game;
        if ply >= MAX_PLY || self.beyond_turn(state) {
            return match game.outcome(state) {
                Some(outcome) => self.terminal_score(state, &outcome, ply),
                None => self.static_eval(state),
            };
        }
        let forcing = self.searcher.evaluator.is_forcing(game, state);
        // Generating the moves is most of the work here, and often the position is good
        // enough as it stands.
        let mut stand_pat = None;
        if self.early_stand_pat && !forcing {
            let score = self.static_eval(state);
            if score >= beta {
                return match game.outcome(state) {
                    Some(outcome) => self.terminal_score(state, &outcome, ply),
                    None => score,
                };
            }
            stand_pat = Some(score);
        }
        let (mut moves, mut order) = self.take_buffers(ply);
        game.generate_moves(state, &mut moves);
        if moves.is_empty() {
            self.return_buffers(ply, moves, order);
            return game
                .outcome(state)
                .map_or(0, |outcome| self.terminal_score(state, &outcome, ply));
        }
        let mut best = -INFINITY;
        if !forcing {
            let total = moves.len();
            moves.retain(|mv| self.searcher.evaluator.is_noisy(game, state, mv));
            if moves.len() < total {
                let stand_pat = stand_pat.unwrap_or_else(|| self.static_eval(state));
                if stand_pat >= beta || moves.is_empty() {
                    self.return_buffers(ply, moves, order);
                    return stand_pat;
                }
                best = stand_pat;
                alpha = alpha.max(stand_pat);
            }
        }
        order.extend(
            moves
                .iter()
                .map(|mv| i64::from(self.searcher.evaluator.move_order_score(game, state, mv))),
        );
        let me = game.current_player(state);
        for i in 0..moves.len() {
            Self::select(&mut moves, &mut order, i);
            let child = game.apply(state, &moves[i]);
            let score = self.quiescence_child(&child, me, ply + 1, alpha, beta);
            if self.aborted {
                break;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        self.return_buffers(ply, moves, order);
        if self.aborted { 0 } else { best }
    }

    /// Whether the search must stop now.
    fn should_stop(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self.stop.load(Ordering::Relaxed) {
            self.aborted = true;
        } else if let Some(deadline) = self.deadline
            && self.nodes.is_multiple_of(CLOCK_INTERVAL)
            && Instant::now() >= deadline
        {
            self.aborted = true;
        }
        self.aborted
    }

    /// The score of a finished game at `ply`, from the side to move's point of view.
    fn terminal_score(&self, state: &G::State, outcome: &Outcome, ply: u8) -> Score {
        let mover = self.game.current_player(state);
        if self.paranoid {
            return paranoid_terminal_score(
                outcome,
                mover,
                self.root_player,
                self.searcher.config.contempt,
                ply,
            );
        }
        terminal_score(
            outcome,
            mover,
            self.root_player,
            self.searcher.config.contempt,
            ply,
        )
    }

    /// Fail-soft negamax with alpha-beta pruning. The score is from the point of view of the
    /// side to move in `state`. After an abort the returned value is meaningless.
    fn negamax(
        &mut self,
        state: &G::State,
        depth: u8,
        ply: u8,
        mut alpha: Score,
        beta: Score,
        allow_null: bool,
    ) -> Score {
        if (depth == 0 || ply >= MAX_PLY) && self.quiescence {
            return self.quiesce(state, ply, alpha, beta);
        }
        self.nodes += 1;
        if self.should_stop() {
            return 0;
        }
        let game = self.game;
        if depth == 0 || ply >= MAX_PLY || self.beyond_turn(state) {
            return match game.outcome(state) {
                Some(outcome) => self.terminal_score(state, &outcome, ply),
                None => self.static_eval(state),
            };
        }

        let key = game.state_hash(state);
        let mut tt_move = None;
        if let Some(entry) = self.searcher.tt.probe(key) {
            if entry.depth >= depth {
                let score = score_from_tt(entry.score, ply);
                match entry.bound {
                    Bound::Exact => return score,
                    Bound::Lower if score >= beta => return score,
                    Bound::Upper if score <= alpha => return score,
                    _ => {}
                }
            }
            tt_move = entry.best_move.clone();
        }

        let me = game.current_player(state);

        // Null-move pruning: if passing still fails high at reduced depth, so would a real move.
        if allow_null
            && self.features.null_move
            && depth >= 3
            && beta.abs() < MATE_BOUND
            && !self.searcher.evaluator.is_forcing(game, state)
            && let Some(passed) = self.searcher.evaluator.null_move(game, state)
        {
            let reduction = if depth >= 6 { 3 } else { 2 };
            let null_depth = depth.saturating_sub(1 + reduction);
            let score = self.child_score(&passed, me, null_depth, ply + 1, beta - 1, beta, false);
            if self.aborted {
                return 0;
            }
            if score >= beta {
                return if is_mate_score(score) { beta } else { score };
            }
        }

        let (mut moves, mut order) = self.take_buffers(ply);
        game.generate_moves(state, &mut moves);

        let score = if moves.is_empty() {
            // `outcome` is `Some` exactly when there are no moves; if a game breaks that
            // contract, treat the position as a draw rather than failing.
            game.outcome(state)
                .map_or(0, |outcome| self.terminal_score(state, &outcome, ply))
        } else {
            for mv in &moves {
                let key = self.order_key(state, mv, tt_move.as_ref(), ply);
                order.push(key);
            }
            let alpha_orig = alpha;
            let mut best_score = -INFINITY;
            let mut best_index = 0;
            let reduce = self.reductions
                && depth >= REDUCTION_MIN_DEPTH
                && !self.searcher.evaluator.is_forcing(game, state);
            for i in 0..moves.len() {
                // Selection sort, one step per move: cutoffs often come early, so sorting
                // the whole list up front would be wasted work.
                Self::select(&mut moves, &mut order, i);
                let child = game.apply(state, &moves[i]);
                let child_depth = self.child_depth(&child, depth, ply);
                let score = if self.reductions && i > 0 {
                    // Not reduced: moves into a forcing position (they were extended), noisy
                    // moves, and any move while the best so far loses by force.
                    let reduction = if reduce
                        && child_depth < depth
                        && alpha.abs() < MATE_BOUND
                        && !self.is_noisy(state, &moves[i])
                    {
                        late_move_reduction(depth, i)
                    } else {
                        0
                    };
                    self.late_move_score(&child, me, child_depth, reduction, ply + 1, alpha, beta)
                } else {
                    self.child_score(&child, me, child_depth, ply + 1, alpha, beta, true)
                };
                if self.aborted {
                    break;
                }
                if score > best_score {
                    best_score = score;
                    best_index = i;
                    if score > alpha {
                        alpha = score;
                        if alpha >= beta {
                            let mv = moves[i].clone();
                            self.record_cutoff(state, &mv, ply, depth);
                            break;
                        }
                    }
                }
            }
            if !self.aborted {
                let (bound, best_move) = if best_score <= alpha_orig {
                    (Bound::Upper, None)
                } else if best_score >= beta {
                    (Bound::Lower, moves.get(best_index).cloned())
                } else {
                    (Bound::Exact, moves.get(best_index).cloned())
                };
                self.searcher
                    .tt
                    .store(key, best_move, score_to_tt(best_score, ply), depth, bound);
            }
            best_score
        };

        self.return_buffers(ply, moves, order);
        if self.aborted { 0 } else { score }
    }
}

/// The score of a finished game at `ply`, from `mover`'s point of view.
///
/// A sole win is a mate. A draw, and a win `mover` shares with others
/// ([`Outcome::Shared`]), score as a draw with contempt: positive for the
/// opponents of `root_player`, negative for it. A result `mover` is not among the winners of
/// is a loss.
fn terminal_score(
    outcome: &Outcome,
    mover: PlayerId,
    root_player: PlayerId,
    contempt: Score,
    ply: u8,
) -> Score {
    let mate = MATE - Score::from(ply);
    if outcome.winner() == Some(mover) {
        mate
    } else if outcome.is_draw() || outcome.is_winner(mover) || outcome.winners().is_empty() {
        let contempt = contempt.clamp(-MAX_EVAL, MAX_EVAL);
        if mover == root_player {
            -contempt
        } else {
            contempt
        }
    } else {
        -mate
    }
}

/// The score of a finished game at `ply`, from `mover`'s point of view, in a paranoid search
/// (more than two seats): the root player's result, negated for its
/// opponents, who all play against it.
///
/// For the root player a sole win is a mate, a draw or a win it shares scores `-contempt`,
/// and any other result (someone else won, alone or shared) is a loss.
fn paranoid_terminal_score(
    outcome: &Outcome,
    mover: PlayerId,
    root_player: PlayerId,
    contempt: Score,
    ply: u8,
) -> Score {
    let mate = MATE - Score::from(ply);
    let for_root = if outcome.winner() == Some(root_player) {
        mate
    } else if outcome.is_draw() || outcome.is_winner(root_player) || outcome.winners().is_empty() {
        -contempt.clamp(-MAX_EVAL, MAX_EVAL)
    } else {
        -mate
    };
    if mover == root_player {
        for_root
    } else {
        -for_root
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use crate::test_game::{
        TicTacToe, TttEvaluator, X_WINS_IN_ONE, minimax, parent_score, position,
    };

    fn cfg(limits: SearchLimits, seed: u64) -> SearchConfig {
        SearchConfig {
            limits,
            tt_bytes: 1 << 16,
            seed: Some(seed),
            ..SearchConfig::default()
        }
    }

    fn searcher(limits: SearchLimits) -> Searcher<TicTacToe, TttEvaluator> {
        Searcher::new(TttEvaluator, cfg(limits, 1))
    }

    fn run(searcher: &mut Searcher<TicTacToe, TttEvaluator>, cells: &str) -> SearchResult<u8> {
        let game = TicTacToe;
        let state = position(cells);
        searcher.search(&game, &state, &AtomicBool::new(false))
    }

    /// Tic-tac-toe in which every move is noisy, and optionally every position forcing.
    #[derive(Clone)]
    struct Noisy {
        forcing: bool,
    }

    impl Evaluator<TicTacToe> for Noisy {
        fn evaluate(&self, game: &TicTacToe, state: &crate::test_game::Board) -> Score {
            TttEvaluator.evaluate(game, state)
        }
        fn uses_quiescence(&self) -> bool {
            true
        }
        fn is_noisy(&self, _: &TicTacToe, _: &crate::test_game::Board, _: &u8) -> bool {
            true
        }
        fn is_forcing(&self, _: &TicTacToe, _: &crate::test_game::Board) -> bool {
            self.forcing
        }
    }

    /// Searches every reachable position with more than one move and compares the score with
    /// exact minimax.
    fn assert_exact<E: Evaluator<TicTacToe>>(
        make: impl Fn() -> E,
        depth: u8,
        features: SearchFeatures,
    ) {
        let game = TicTacToe;
        let mut memo = std::collections::HashMap::new();
        for state in crate::test_game::reachable_states() {
            if game.legal_moves(&state).len() < 2 {
                continue;
            }
            let config = SearchConfig {
                features,
                ..cfg(SearchLimits::depth(depth), 1)
            };
            let mut searcher = Searcher::new(make(), config);
            let result = searcher.search(&game, &state, &AtomicBool::new(false));
            let exact = crate::test_game::minimax(&state, &mut memo);
            assert_eq!(result.score, exact, "{state:?}");
        }
    }

    #[test]
    fn quiescence_through_all_noisy_moves_reaches_the_end() {
        // Depth 1, but every move is noisy and none may stand pat: the quiescence search must
        // play every line out and find the exact value.
        assert_exact(|| Noisy { forcing: false }, 1, SearchFeatures::ALL);
    }

    #[test]
    fn forcing_positions_are_answered_with_every_move_and_extended() {
        assert_exact(|| Noisy { forcing: true }, 1, SearchFeatures::ALL);
        let no_quiescence = SearchFeatures {
            quiescence: false,
            ..SearchFeatures::ALL
        };
        // Extensions alone: always forcing, so each iteration reaches twice its depth.
        assert_exact(|| Noisy { forcing: true }, 5, no_quiescence);
    }

    /// Tic-tac-toe with late-move reductions and early stand-pat, and an evaluation that
    /// always claims to be winning.
    #[derive(Clone)]
    struct OptedIn;

    impl Evaluator<TicTacToe> for OptedIn {
        fn evaluate(&self, _: &TicTacToe, _: &crate::test_game::Board) -> Score {
            500
        }
        fn uses_quiescence(&self) -> bool {
            true
        }
        fn stands_pat_early(&self) -> bool {
            true
        }
        fn reduces_late_moves(&self) -> bool {
            true
        }
    }

    #[test]
    fn late_move_reductions_lose_nothing_with_depth_to_spare() {
        // Deep enough for every reduced line to reach the end of the game. A faster win may
        // be overlooked on the way, so only who wins is compared.
        let game = TicTacToe;
        let mut memo = HashMap::new();
        for state in crate::test_game::reachable_states() {
            if game.legal_moves(&state).len() < 2 {
                continue;
            }
            let mut searcher = Searcher::new(OptedIn, cfg(SearchLimits::depth(30), 1));
            let result = searcher.search(&game, &state, &AtomicBool::new(false));
            let exact = minimax(&state, &mut memo);
            assert_eq!(result.score.signum(), exact.signum(), "{state:?}");
        }
    }

    #[test]
    fn an_early_stand_pat_still_sees_the_end_of_the_game() {
        // The winning move ends the game at the horizon, where the evaluation is good for
        // the loser.
        let mut s = Searcher::new(OptedIn, cfg(SearchLimits::depth(1), 1));
        let state = position(X_WINS_IN_ONE);
        let result = s.search(&TicTacToe, &state, &AtomicBool::new(false));
        assert_eq!(
            (result.best_move, result.score),
            (Some(2), MATE - 1),
            "{result:?}"
        );
    }

    #[test]
    fn both_opt_ins_default_to_off() {
        // The switches alone change nothing: a game that does not ask for the improvements is
        // searched as before, node for node.
        let features = SearchFeatures {
            early_stand_pat: false,
            late_move_reductions: false,
            ..SearchFeatures::ALL
        };
        for cells in [".........", "X...O....", X_WINS_IN_ONE] {
            let run = |features| {
                let config = SearchConfig {
                    features,
                    ..cfg(SearchLimits::depth(9), 1)
                };
                let mut s = Searcher::new(Noisy { forcing: false }, config);
                let result = s.search(&TicTacToe, &position(cells), &AtomicBool::new(false));
                (result.best_move, result.score, result.nodes)
            };
            assert_eq!(run(SearchFeatures::ALL), run(features), "{cells}");
        }
    }

    #[test]
    fn late_moves_are_reduced_more_the_later_and_deeper() {
        assert_eq!(late_move_reduction(2, 100), 0);
        assert_eq!(late_move_reduction(10, 2), 0);
        assert_eq!(late_move_reduction(6, 10), 2);
        for depth in 3..MAX_DEPTH {
            for index in 3..600 {
                let r = late_move_reduction(depth, index);
                assert!(r <= late_move_reduction(depth + 1, index));
                assert!(r <= late_move_reduction(depth, index + 1));
                assert!(r < 16);
            }
        }
    }

    #[test]
    fn every_feature_combination_keeps_exact_scores() {
        for features in [SearchFeatures::NONE, SearchFeatures::ALL] {
            assert_exact(|| TttEvaluator, 9, features);
        }
        let killers_only = SearchFeatures {
            killers: true,
            ..SearchFeatures::NONE
        };
        let history_only = SearchFeatures {
            history: true,
            ..SearchFeatures::NONE
        };
        assert_exact(|| TttEvaluator, 9, killers_only);
        assert_exact(|| TttEvaluator, 9, history_only);
    }

    #[test]
    fn history_slots_are_stable() {
        assert_eq!(history_slot(&3u8), history_slot(&3u8));
        assert!(history_slot(&(1u8, 2u8)) < HISTORY_SLOTS);
    }

    #[test]
    fn perfect_play_from_the_start_is_a_draw() {
        let mut s = searcher(SearchLimits::depth(9));
        let result = run(&mut s, ".........");
        assert_eq!(result.score, 0);
        assert_eq!(result.depth, 9);
        assert!(result.best_move.is_some());
    }

    #[test]
    fn takes_an_immediate_win_and_prefers_it_to_a_slower_one() {
        let mut s = searcher(SearchLimits::depth(9));
        let result = run(&mut s, X_WINS_IN_ONE);
        // X can win at once on square 2 (or later in other ways).
        assert_eq!(result.best_move, Some(2));
        assert_eq!(result.score, MATE - 1);
        assert_eq!(crate::mate_distance(result.score), Some(1));
    }

    #[test]
    fn blocks_an_immediate_threat() {
        // O to move; X threatens 0-1-2. O must block on 2.
        let mut s = searcher(SearchLimits::depth(9));
        let result = run(&mut s, "XX..O....");
        assert_eq!(result.best_move, Some(2));
    }

    /// Every reachable position with at least two marks: the search (sharing one table across
    /// all of them) must give exactly the scores of a plain minimax, which also checks that it
    /// prefers fast wins and slow losses, and its move must achieve that score.
    #[test]
    fn scores_match_plain_minimax_everywhere() {
        let game = TicTacToe;
        let mut s = searcher(SearchLimits::depth(9));
        let mut memo = std::collections::HashMap::new();
        let mut checked = 0;
        for state in crate::test_game::reachable_states() {
            if state.marks() < 2 || game.outcome(&state).is_some() {
                continue;
            }
            let expected = crate::test_game::minimax(&state, &mut memo);
            let result = s.search(&game, &state, &AtomicBool::new(false));
            assert_eq!(result.score, expected, "{state:?}");
            let mv = result.best_move.unwrap();
            let child = game.apply(&state, &mv);
            let achieved =
                crate::test_game::parent_score(crate::test_game::minimax(&child, &mut memo));
            assert_eq!(achieved, expected, "{state:?} {mv}");
            checked += 1;
        }
        assert!(checked > 4000, "{checked}");
    }

    #[test]
    fn a_forced_move_returns_instantly() {
        let mut s = searcher(SearchLimits::depth(9));
        // One empty square left.
        let result = run(&mut s, "XOXXOOOX.");
        assert_eq!(result.best_move, Some(8));
        assert_eq!(result.nodes, 0);
        assert_eq!(result.depth, 0);
    }

    #[test]
    fn a_finished_game_has_no_move() {
        let mut s = searcher(SearchLimits::depth(9));
        let result = run(&mut s, "XXXOO....");
        assert_eq!(result.best_move, None);
    }

    #[test]
    fn a_stop_before_the_search_still_returns_a_legal_move() {
        let mut s = searcher(SearchLimits::depth(9));
        let game = TicTacToe;
        let state = position(".........");
        let result = s.search(&game, &state, &AtomicBool::new(true));
        let mv = result.best_move.unwrap();
        assert!(game.is_legal(&state, &mv));
        assert_eq!(result.depth, 0);
    }

    #[test]
    fn a_shared_win_scores_as_a_draw_for_the_sharers_and_a_loss_for_the_rest() {
        use tabletop_core::DrawReason;
        let (a, b, c) = (PlayerId::FIRST, PlayerId::SECOND, PlayerId::new(2));
        let shared = Outcome::Shared(vec![a, c]);
        let mate = MATE - 3;
        // A sharer scores like a draw: contempt for the root player, nothing else.
        assert_eq!(terminal_score(&shared, a, a, 40, 3), -40);
        assert_eq!(terminal_score(&shared, c, a, 40, 3), 40);
        assert_eq!(terminal_score(&shared, a, a, 0, 3), 0);
        // A seat outside the list lost.
        assert_eq!(terminal_score(&shared, b, a, 40, 3), -mate);
        // Win and Draw are scored as before.
        assert_eq!(terminal_score(&Outcome::Win(b), b, a, 40, 3), mate);
        assert_eq!(terminal_score(&Outcome::Win(b), a, a, 40, 3), -mate);
        let draw = Outcome::Draw(DrawReason::BoardFull);
        assert_eq!(terminal_score(&draw, a, a, 40, 3), -40);
        assert_eq!(terminal_score(&draw, b, a, 40, 3), 40);
    }

    #[test]
    fn more_than_two_seats_are_searched_paranoid() {
        use crate::test_game::{Pile, PileEvaluator, TakeAway, paranoid_wins};
        // Two seats are the plain game; three and four are paranoid. Extra turns included.
        for players in 2..=4 {
            let game = TakeAway { players };
            let mut searcher = Searcher::new(PileEvaluator, cfg(SearchLimits::depth(40), 1));
            for stones in 1..=13 {
                for turn in 0..players {
                    let state = Pile {
                        stones,
                        turn,
                        winner: None,
                    };
                    let result = searcher.search(&game, &state, &AtomicBool::new(false));
                    let wins = paranoid_wins(&game, &state, turn);
                    assert!(is_mate_score(result.score), "{players} {stones} {turn}");
                    assert_eq!(result.score > 0, wins, "{players} seats, {stones} stones");
                    let mv = result.best_move.expect("a move");
                    if wins {
                        let child = game.apply(&state, &mv);
                        assert!(paranoid_wins(&game, &child, turn), "a winning move");
                    }
                }
            }
        }
    }

    #[test]
    fn a_paranoid_search_scores_from_the_root_players_side() {
        use crate::test_game::{Pile, PileEvaluator, TakeAway};
        let state = Pile {
            stones: 9,
            turn: 0,
            winner: None,
        };
        let pick = |players| {
            let game = TakeAway { players };
            let mut searcher = Searcher::new(PileEvaluator, cfg(SearchLimits::depth(1), 1));
            let result = searcher.search(&game, &state, &AtomicBool::new(false));
            (result.best_move, result.score)
        };
        // Three seats: seat 0 keeps the pile big (`evaluate_for`).
        assert_eq!(pick(3), (Some(1), 80));
        // Two seats: the plain negamax reads `evaluate` for the opponent and negates it.
        assert_eq!(pick(2), (Some(2), -70));
    }

    #[test]
    fn paranoid_results_are_scored_for_the_root_player() {
        let (a, b, c) = (PlayerId::new(0), PlayerId::new(1), PlayerId::new(2));
        let mate = MATE - 3;
        let score = |outcome: &Outcome, mover| paranoid_terminal_score(outcome, mover, a, 25, 3);
        let b_wins = Outcome::Win(b);
        assert_eq!(score(&b_wins, a), -mate);
        assert_eq!(score(&b_wins, c), mate, "a win for the coalition");
        assert_eq!(score(&Outcome::Win(a), b), -mate);
        let shared = Outcome::shared([a, c]).expect("shared");
        assert_eq!(score(&shared, a), -25);
        assert_eq!(score(&shared, b), 25);
        let others = Outcome::shared([b, c]).expect("shared");
        assert_eq!(score(&others, a), -mate);
        let draw = Outcome::Draw(tabletop_core::DrawReason::Agreement);
        assert_eq!((score(&draw, a), score(&draw, c)), (-25, 25));
    }

    #[test]
    fn score_moves_scores_every_move_exactly() {
        let mut memo = HashMap::new();
        let mut s = searcher(SearchLimits::depth(9));
        for cells in [".........", "X...O....", X_WINS_IN_ONE, "XOXXOOOX."] {
            let state = position(cells);
            let (result, scores) = s.score_moves(&TicTacToe, &state, &AtomicBool::new(false));
            assert_eq!(scores.len(), TicTacToe.legal_moves(&state).len());
            assert_eq!(scores.first().map(|(mv, _)| *mv), result.best_move);
            assert!(scores.windows(2).all(|w| w[0].1 >= w[1].1), "best first");
            for (mv, score) in scores {
                let exact = parent_score(minimax(&TicTacToe.apply(&state, &mv), &mut memo));
                assert_eq!(score, exact, "{cells} move {mv}");
            }
        }
        let over = position("XXXOO....");
        assert!(
            s.score_moves(&TicTacToe, &over, &AtomicBool::new(false))
                .1
                .is_empty()
        );
    }

    #[test]
    fn the_turn_horizon_searches_the_own_turn_only() {
        let horizon = |limits| SearchConfig {
            turn_horizon: true,
            ..cfg(limits, 1)
        };
        // Tic-tac-toe: every reply is cut off, so each move scores its child as it stands.
        let mut s = Searcher::new(TttEvaluator, horizon(SearchLimits::depth(9)));
        for cells in [".........", "X...O....", X_WINS_IN_ONE] {
            let state = position(cells);
            let (_, scores) = s.score_moves(&TicTacToe, &state, &AtomicBool::new(false));
            for (mv, score) in scores {
                let child = TicTacToe.apply(&state, &mv);
                let expected = match TicTacToe.outcome(&child) {
                    Some(_) => MATE - 1,
                    None => -TttEvaluator.evaluate(&TicTacToe, &child),
                };
                assert_eq!(score, expected, "{cells} move {mv}");
            }
        }
        // Take-away: an extra turn is still the searching player's turn.
        use crate::test_game::{Pile, PileEvaluator, TakeAway};
        let game = TakeAway { players: 2 };
        let state = Pile {
            stones: 2,
            turn: 0,
            winner: None,
        };
        let mut s = Searcher::new(PileEvaluator, horizon(SearchLimits::depth(4)));
        let (_, scores) = s.score_moves(&game, &state, &AtomicBool::new(false));
        assert_eq!(scores, vec![(2, MATE - 1), (1, MATE - 2)]);
    }

    #[test]
    fn contempt_makes_draws_unattractive_for_the_ai_only() {
        let mut config = searcher(SearchLimits::depth(9)).config;
        config.contempt = 50;
        let mut s = Searcher::new(TttEvaluator, config);
        let result = run(&mut s, ".........");
        assert_eq!(result.score, -50);
    }

    #[test]
    fn the_table_makes_a_repeated_search_cheaper() {
        let mut s = searcher(SearchLimits::depth(9));
        let first = run(&mut s, ".........");
        let second = run(&mut s, ".........");
        assert!(second.nodes < first.nodes);
        assert_eq!(first.score, second.score);
        s.clear();
        assert_eq!(run(&mut s, ".........").nodes, first.nodes);
    }

    fn picks(config: SearchConfig, cells: &str, n: usize) -> Vec<u8> {
        let game = TicTacToe;
        let state = position(cells);
        let mut s = Searcher::new(TttEvaluator, config);
        (0..n)
            .map(|_| {
                s.search(&game, &state, &AtomicBool::new(false))
                    .best_move
                    .unwrap()
            })
            .collect()
    }

    fn distinct(mut moves: Vec<u8>) -> Vec<u8> {
        moves.sort_unstable();
        moves.dedup();
        moves
    }

    #[test]
    fn mistakes_are_repeatable_with_a_seed_and_vary() {
        let config = SearchConfig {
            mistakes: Mistakes {
                chance: 0.5,
                top_n: 9,
                margin: 1_000,
            },
            ..cfg(SearchLimits::depth(2), 42)
        };
        let a = picks(config, ".........", 30);
        assert_eq!(a, picks(config, ".........", 30));
        assert!(distinct(a).len() > 1, "mistakes never varied");
    }

    #[test]
    fn mistakes_happen_at_about_their_chance() {
        // From the empty board at depth 1 the centre scores best by far; with a huge margin
        // a mistake picks one of the other eight squares.
        let config = SearchConfig {
            mistakes: Mistakes {
                chance: 0.25,
                top_n: 9,
                margin: 100_000,
            },
            ..cfg(SearchLimits::depth(1), 7)
        };
        let best = picks(cfg(SearchLimits::depth(1), 7), ".........", 1)[0];
        let moves = picks(config, ".........", 400);
        let mistakes = moves.iter().filter(|&&m| m != best).count();
        assert!((60..=140).contains(&mistakes), "{mistakes} mistakes in 400");
    }

    #[test]
    fn mistakes_stay_within_the_margin() {
        // With a margin of 1 only moves scoring like the best are candidates.
        let exact = picks(cfg(SearchLimits::depth(9), 3), "X...O....", 1)[0];
        let config = SearchConfig {
            mistakes: Mistakes {
                chance: 1.0,
                top_n: 9,
                margin: 1,
            },
            ..cfg(SearchLimits::depth(9), 3)
        };
        let game = TicTacToe;
        let state = position("X...O....");
        let mut full = Searcher::new(TttEvaluator, cfg(SearchLimits::depth(9), 3));
        let best = full.search(&game, &state, &AtomicBool::new(false)).score;
        for mv in picks(config, "X...O....", 20) {
            let child = game.apply(&state, &mv);
            let mut s = Searcher::new(TttEvaluator, cfg(SearchLimits::depth(9), 3));
            let score = -s.search(&game, &child, &AtomicBool::new(false)).score;
            assert!(score >= best, "{mv} scores {score}, best {best} ({exact})");
        }
    }

    #[test]
    fn mistakes_never_miss_a_forced_win() {
        for seed in 0..10 {
            let config = SearchConfig {
                mistakes: Mistakes {
                    chance: 1.0,
                    top_n: 9,
                    margin: 1_000,
                },
                opening: Opening {
                    moves: 5,
                    margin: 1_000,
                },
                noise: 100,
                ..cfg(SearchLimits::depth(9), seed)
            };
            let mut s = Searcher::new(TttEvaluator, config);
            assert_eq!(run(&mut s, X_WINS_IN_ONE).best_move, Some(2));
        }
    }

    #[test]
    fn opening_variety_applies_only_to_the_first_moves() {
        let config = SearchConfig {
            opening: Opening {
                moves: 3,
                margin: 100_000,
            },
            ..cfg(SearchLimits::depth(1), 9)
        };
        let best = picks(cfg(SearchLimits::depth(1), 9), ".........", 1)[0];
        let game = TicTacToe;
        let state = position(".........");
        let mut seen = Vec::new();
        for seed in 0..20 {
            let mut s = Searcher::new(
                TttEvaluator,
                SearchConfig {
                    seed: Some(seed),
                    ..config
                },
            );
            let mut moves: Vec<u8> = (0..6)
                .map(|_| {
                    s.search(&game, &state, &AtomicBool::new(false))
                        .best_move
                        .unwrap()
                })
                .collect();
            assert!(moves.split_off(3).iter().all(|&m| m == best));
            seen.extend(moves);
        }
        assert!(distinct(seen).len() > 1, "opening variety never varied");
    }

    #[test]
    fn noise_is_bounded_and_repeatable() {
        for key in 0..1_000u64 {
            let n = noise(key, 17, 30);
            assert!((-30..=30).contains(&n));
            assert_eq!(n, noise(key, 17, 30));
        }
        assert_eq!(noise(5, 17, 0), 0);
        let config = SearchConfig {
            noise: 300,
            ..cfg(SearchLimits::depth(2), 11)
        };
        assert_eq!(picks(config, "X........", 5), picks(config, "X........", 5));
    }

    #[test]
    fn reapplying_the_same_seed_does_not_replay_the_random_choices() {
        let config = SearchConfig {
            mistakes: Mistakes {
                chance: 0.5,
                top_n: 9,
                margin: 100_000,
            },
            ..cfg(SearchLimits::depth(1), 5)
        };
        let game = TicTacToe;
        let state = position(".........");
        let mut s = Searcher::new(TttEvaluator, config);
        let moves: Vec<u8> = (0..30)
            .map(|_| {
                s.set_config(config);
                s.search(&game, &state, &AtomicBool::new(false))
                    .best_move
                    .unwrap()
            })
            .collect();
        assert!(distinct(moves).len() > 1);
    }

    #[test]
    fn mate_scores_round_trip_through_the_table() {
        for ply in [0u8, 1, 7, 63] {
            for score in [MATE - 10, -(MATE - 10), 123, -456] {
                assert_eq!(score_from_tt(score_to_tt(score, ply), ply), score);
            }
        }
    }

    #[test]
    fn effective_depth_is_clamped() {
        assert_eq!(SearchLimits::depth(0).effective_depth(), 1);
        assert_eq!(SearchLimits::depth(200).effective_depth(), MAX_DEPTH);
        assert_eq!(SearchLimits::default().effective_depth(), MAX_DEPTH);
    }
}
