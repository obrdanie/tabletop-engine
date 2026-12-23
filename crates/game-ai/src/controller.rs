//! [`AiController`]: the computer as a [`PlayerController`].

use std::sync::Arc;

use tabletop_core::{ControllerError, ControllerPoll, Game, PlayerController};

use crate::{AiProfile, Evaluator, SearchConfig, SearchResult, SearchTask, Searcher, TaskPoll};

/// A search in progress and the position it is for.
struct Thinking<G: Game, E> {
    task: SearchTask<G, E>,
    state: G::State,
}

/// Drives a seat with the search AI.
///
/// The first poll in a position starts a search on a background thread and returns
/// [`ControllerPoll::Pending`]; a later poll returns the move once the search is done. A
/// position with exactly one legal move is answered at once without a thread. If the position
/// changes while the AI thinks (undo, new game), the search is stopped and a new one started.
pub struct AiController<G: Game, E> {
    game: Arc<G>,
    evaluator: E,
    config: SearchConfig,
    /// The idle searcher, kept between moves so that its transposition table is reused.
    searcher: Option<Box<Searcher<G, E>>>,
    thinking: Option<Thinking<G, E>>,
    /// A cancelled search that may still hand its searcher back.
    cancelled: Option<SearchTask<G, E>>,
    last_result: Option<SearchResult<G::Move>>,
}

impl<G: Game, E: Evaluator<G> + Clone + Send + 'static> AiController<G, E> {
    /// Creates a controller for `game` with an explicit configuration.
    #[must_use]
    pub fn new(game: Arc<G>, evaluator: E, config: SearchConfig) -> Self {
        AiController {
            game,
            evaluator,
            config,
            searcher: None,
            thinking: None,
            cancelled: None,
            last_result: None,
        }
    }

    /// Creates a controller for `game` that plays like `profile`: its style is applied to the
    /// evaluator and the rest becomes the search configuration. `seed` makes every random
    /// choice repeatable.
    #[must_use]
    pub fn with_profile(
        game: Arc<G>,
        mut evaluator: E,
        profile: &AiProfile,
        seed: Option<u64>,
    ) -> Self {
        evaluator.set_style(&profile.style);
        Self::new(game, evaluator, profile.search_config(seed))
    }

    /// The configuration used for the next search.
    #[must_use]
    pub fn config(&self) -> &SearchConfig {
        &self.config
    }

    /// Changes the configuration from the next search on.
    pub fn set_config(&mut self, config: SearchConfig) {
        self.config = config;
    }

    /// The result of the last finished search (depth, score, nodes), for display.
    #[must_use]
    pub fn last_result(&self) -> Option<&SearchResult<G::Move>> {
        self.last_result.as_ref()
    }

    /// Whether a search is running.
    #[must_use]
    pub fn is_thinking(&self) -> bool {
        self.thinking.is_some()
    }

    /// An idle searcher: the kept one or the one a cancelled search hands back, if any.
    fn take_idle_searcher(&mut self) -> Option<Box<Searcher<G, E>>> {
        self.searcher.take().or_else(|| {
            let cancelled = self.cancelled.take()?;
            match cancelled.try_finish() {
                TaskPoll::Done(searcher, _) => Some(searcher),
                // Still unwinding: dropping the task lets it finish on its own.
                TaskPoll::Pending | TaskPoll::Lost => None,
            }
        })
    }

    /// A function that readies the searcher for the next search on the worker thread: the
    /// idle one reconfigured, or a new one. Both may allocate a large transposition table,
    /// which must not happen on the polling (UI) thread.
    fn searcher_maker(&mut self) -> impl FnOnce() -> Box<Searcher<G, E>> + Send + 'static {
        let idle = self.take_idle_searcher();
        let evaluator = self.evaluator.clone();
        let config = self.config;
        move || match idle {
            Some(mut searcher) => {
                searcher.set_config(config);
                searcher
            }
            None => Box::new(Searcher::new(evaluator, config)),
        }
    }

    fn start(&mut self, game: &G, state: &G::State) -> ControllerPoll<G::Move> {
        let mut legal = game.legal_moves(state);
        match legal.len() {
            0 => {
                return ControllerPoll::Failed(ControllerError::Internal(
                    "the AI was asked to move in a finished game".to_owned(),
                ));
            }
            1 => {
                return legal
                    .pop()
                    .map_or(ControllerPoll::Pending, ControllerPoll::Ready);
            }
            _ => {}
        }
        let make = self.searcher_maker();
        match SearchTask::spawn_with(make, Arc::clone(&self.game), state.clone()) {
            Ok(task) => {
                self.thinking = Some(Thinking {
                    task,
                    state: state.clone(),
                });
                ControllerPoll::Pending
            }
            Err(err) => ControllerPoll::Failed(ControllerError::Internal(format!(
                "could not start the AI thread: {err}"
            ))),
        }
    }
}

impl<G: Game, E: Evaluator<G> + Clone + Send + 'static> PlayerController<G> for AiController<G, E> {
    fn poll(&mut self, game: &G, state: &G::State) -> ControllerPoll<G::Move> {
        if game.rules() != self.game.rules() {
            return ControllerPoll::Failed(ControllerError::Internal(
                "the AI was built for a game with different rules".to_owned(),
            ));
        }
        if self.thinking.as_ref().is_some_and(|t| t.state != *state) {
            self.cancel();
        }
        let Some(thinking) = &self.thinking else {
            return self.start(game, state);
        };
        match thinking.task.try_finish() {
            TaskPoll::Pending => ControllerPoll::Pending,
            TaskPoll::Done(searcher, result) => {
                self.searcher = Some(searcher);
                self.thinking = None;
                let best = result.best_move.clone();
                self.last_result = Some(result);
                match best {
                    Some(mv) if game.is_legal(state, &mv) => ControllerPoll::Ready(mv),
                    _ => ControllerPoll::Failed(ControllerError::Internal(
                        "the AI search returned no legal move".to_owned(),
                    )),
                }
            }
            TaskPoll::Lost => {
                self.thinking = None;
                ControllerPoll::Failed(ControllerError::Internal(
                    "the AI worker thread stopped unexpectedly".to_owned(),
                ))
            }
        }
    }

    fn cancel(&mut self) {
        if let Some(thinking) = self.thinking.take() {
            thinking.task.stop();
            self.cancelled = Some(thinking.task);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::test_game::{TicTacToe, TttEvaluator, X_WINS_IN_ONE, position};
    use crate::{SearchLimits, StyleAxes};

    fn controller() -> AiController<TicTacToe, TttEvaluator> {
        AiController::new(
            Arc::new(TicTacToe),
            TttEvaluator,
            SearchConfig {
                limits: SearchLimits::depth(9),
                tt_bytes: 1 << 16,
                seed: Some(7),
                ..SearchConfig::default()
            },
        )
    }

    fn poll_until_ready(
        ai: &mut AiController<TicTacToe, TttEvaluator>,
        state: &crate::test_game::Board,
    ) -> u8 {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match ai.poll(&TicTacToe, state) {
                ControllerPoll::Ready(mv) => return mv,
                ControllerPoll::Pending => {
                    assert!(Instant::now() < deadline, "the AI never answered");
                    std::thread::sleep(Duration::from_millis(1));
                }
                other => panic!("unexpected {other:?}"),
            }
        }
    }

    #[test]
    fn answers_through_the_background_thread() {
        let mut ai = controller();
        let state = position(X_WINS_IN_ONE);
        assert_eq!(ai.poll(&TicTacToe, &state), ControllerPoll::Pending);
        assert!(ai.is_thinking());
        assert_eq!(poll_until_ready(&mut ai, &state), 2);
        assert!(!ai.is_thinking());
        assert!(ai.last_result().is_some());
    }

    #[test]
    fn a_forced_move_is_answered_on_the_first_poll() {
        let mut ai = controller();
        let state = position("XOXXOOOX.");
        assert_eq!(ai.poll(&TicTacToe, &state), ControllerPoll::Ready(8));
        assert!(!ai.is_thinking());
    }

    #[test]
    fn a_changed_position_restarts_the_search() {
        let mut ai = controller();
        let empty = position(".........");
        assert_eq!(ai.poll(&TicTacToe, &empty), ControllerPoll::Pending);
        // Undo/new game: the position changes underneath the AI.
        let state = position(X_WINS_IN_ONE);
        assert_eq!(poll_until_ready(&mut ai, &state), 2);
    }

    #[test]
    fn cancel_then_poll_starts_afresh() {
        let mut ai = controller();
        let empty = position(".........");
        assert_eq!(ai.poll(&TicTacToe, &empty), ControllerPoll::Pending);
        ai.cancel();
        assert!(!ai.is_thinking());
        let mv = poll_until_ready(&mut ai, &empty);
        assert!(TicTacToe.is_legal(&empty, &mv));
    }

    #[test]
    fn a_finished_game_fails_cleanly() {
        let mut ai = controller();
        let over = position("XXXOO....");
        assert!(matches!(
            ai.poll(&TicTacToe, &over),
            ControllerPoll::Failed(_)
        ));
    }

    /// An evaluator that remembers the style it was given.
    #[derive(Clone, Default)]
    struct Styled(Option<StyleAxes>);

    impl Evaluator<TicTacToe> for Styled {
        fn evaluate(&self, _: &TicTacToe, _: &crate::test_game::Board) -> crate::Score {
            0
        }
        fn set_style(&mut self, style: &StyleAxes) {
            self.0 = Some(*style);
        }
    }

    #[test]
    fn with_profile_applies_the_style_and_the_config() {
        let style = StyleAxes {
            aggression: 0.5,
            risk: -0.25,
            materialism: 1.0,
        };
        let profile = AiProfile {
            max_depth: 3,
            contempt: 40,
            style,
            ..AiProfile::FULL_STRENGTH
        };
        let ai =
            AiController::with_profile(Arc::new(TicTacToe), Styled::default(), &profile, Some(1));
        assert_eq!(ai.evaluator.0, Some(style));
        assert_eq!(*ai.config(), profile.search_config(Some(1)));
        // An evaluator that ignores style still works.
        let plain = AiController::with_profile(Arc::new(TicTacToe), TttEvaluator, &profile, None);
        assert_eq!(plain.config().contempt, 40);
    }
}
