//! [`DeterminizedController`]: a computer seat in a game with hidden information.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};

use tabletop_core::{ControllerError, ControllerPoll, HiddenInfo, PlayerController, PlayerId};

use crate::{
    AiProfile, DeterminizedConfig, DeterminizedResult, DeterminizedSearcher, HiddenInfoEvaluator,
};

/// A finished search: the searcher handed back and its result.
type Finished<G, E> = (
    Box<DeterminizedSearcher<G, E>>,
    DeterminizedResult<<G as tabletop_core::Game>::Move>,
);

/// A determinized search running on its own thread: the searcher
/// is built or reconfigured there and handed back with the result.
struct Task<G: HiddenInfo, E> {
    stop: Arc<AtomicBool>,
    receiver: Receiver<Finished<G, E>>,
}

/// The answer of [`Task::try_finish`].
enum Poll<G: HiddenInfo, E> {
    Pending,
    Done(Box<DeterminizedSearcher<G, E>>, DeterminizedResult<G::Move>),
    Lost,
}

impl<G: HiddenInfo, E: HiddenInfoEvaluator<G> + Send + 'static> Task<G, E> {
    /// Starts choosing a move for `viewer` from `view` on a new thread. The thread gets the
    /// view only, never the true state.
    fn spawn(
        make: impl FnOnce() -> Box<DeterminizedSearcher<G, E>> + Send + 'static,
        game: Arc<G>,
        view: G::View,
        viewer: PlayerId,
    ) -> std::io::Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let (sender, receiver) = mpsc::channel();
        let flag = Arc::clone(&stop);
        std::thread::Builder::new()
            .name("tabletop-ai determinized search".to_owned())
            .spawn(move || {
                let mut searcher = make();
                let result = searcher.search(&game, &view, viewer, &flag);
                // The receiver may be gone if the task was dropped; nothing to do then.
                let _ = sender.send((searcher, result));
            })?;
        Ok(Task { stop, receiver })
    }
}

impl<G: HiddenInfo, E> Task<G, E> {
    fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    fn try_finish(&self) -> Poll<G, E> {
        match self.receiver.try_recv() {
            Ok((searcher, result)) => Poll::Done(searcher, result),
            Err(TryRecvError::Empty) => Poll::Pending,
            Err(TryRecvError::Disconnected) => Poll::Lost,
        }
    }
}

impl<G: HiddenInfo, E> Drop for Task<G, E> {
    fn drop(&mut self) {
        self.stop();
    }
}

/// A search in progress and the view it is for.
struct Thinking<G: HiddenInfo, E> {
    task: Task<G, E>,
    viewer: PlayerId,
    view: G::View,
}

/// Drives a seat of a [`HiddenInfo`] game with the determinized search.
///
/// Like [`AiController`](crate::AiController) it is polled and never blocks: the first poll
/// starts a search on a background thread, a later poll returns its move. The session hands
/// every controller the true state; this one reads only the seat's
/// [`view`](HiddenInfo::view) of it and gives the worker thread nothing else, so the
/// computer never plays with the opponents' cards face up. The one other use of the true
/// state is the referee's check that the move found is legal. If the view changes while the
/// AI thinks (undo, new game), the search is stopped and a new one started.
pub struct DeterminizedController<G: HiddenInfo, E> {
    game: Arc<G>,
    evaluator: E,
    config: DeterminizedConfig,
    /// The idle searcher, kept between moves so that its transposition table is reused.
    searcher: Option<Box<DeterminizedSearcher<G, E>>>,
    thinking: Option<Thinking<G, E>>,
    /// A cancelled search that may still hand its searcher back.
    cancelled: Option<Task<G, E>>,
    last_result: Option<DeterminizedResult<G::Move>>,
}

impl<G: HiddenInfo, E: HiddenInfoEvaluator<G> + Clone + Send + 'static>
    DeterminizedController<G, E>
{
    /// Creates a controller for `game` with an explicit configuration.
    #[must_use]
    pub fn new(game: Arc<G>, evaluator: E, config: DeterminizedConfig) -> Self {
        DeterminizedController {
            game,
            evaluator,
            config,
            searcher: None,
            thinking: None,
            cancelled: None,
            last_result: None,
        }
    }

    /// Creates a controller for `game` that plays like `profile`
    /// ([`AiProfile::determinized_config`]): its style is applied to the evaluator, its
    /// mistakes and noise also set how much of the public history it remembers. `seed` makes
    /// every random choice repeatable.
    #[must_use]
    pub fn with_profile(
        game: Arc<G>,
        mut evaluator: E,
        profile: &AiProfile,
        seed: Option<u64>,
    ) -> Self {
        evaluator.set_style(&profile.style);
        Self::new(game, evaluator, profile.determinized_config(seed))
    }

    /// The configuration used for the next search.
    #[must_use]
    pub fn config(&self) -> &DeterminizedConfig {
        &self.config
    }

    /// Changes the configuration from the next search on.
    pub fn set_config(&mut self, config: DeterminizedConfig) {
        self.config = config;
    }

    /// The result of the last finished search, for display.
    #[must_use]
    pub fn last_result(&self) -> Option<&DeterminizedResult<G::Move>> {
        self.last_result.as_ref()
    }

    /// Whether a search is running.
    #[must_use]
    pub fn is_thinking(&self) -> bool {
        self.thinking.is_some()
    }

    /// An idle searcher: the kept one or the one a cancelled search hands back, if any.
    fn take_idle_searcher(&mut self) -> Option<Box<DeterminizedSearcher<G, E>>> {
        self.searcher.take().or_else(|| {
            let cancelled = self.cancelled.take()?;
            match cancelled.try_finish() {
                Poll::Done(searcher, _) => Some(searcher),
                // Still unwinding: dropping the task lets it finish on its own.
                Poll::Pending | Poll::Lost => None,
            }
        })
    }

    fn start(&mut self, viewer: PlayerId, view: G::View) -> ControllerPoll<G::Move> {
        let idle = self.take_idle_searcher();
        let evaluator = self.evaluator.clone();
        let config = self.config;
        // Built or reconfigured on the worker thread: the table may be large.
        let make = move || match idle {
            Some(mut searcher) => {
                searcher.set_config(config);
                searcher
            }
            None => Box::new(DeterminizedSearcher::new(evaluator, config)),
        };
        match Task::spawn(make, Arc::clone(&self.game), view.clone(), viewer) {
            Ok(task) => {
                self.thinking = Some(Thinking { task, viewer, view });
                ControllerPoll::Pending
            }
            Err(err) => ControllerPoll::Failed(ControllerError::Internal(format!(
                "could not start the AI thread: {err}"
            ))),
        }
    }
}

impl<G: HiddenInfo, E: HiddenInfoEvaluator<G> + Clone + Send + 'static> PlayerController<G>
    for DeterminizedController<G, E>
{
    fn poll(&mut self, game: &G, state: &G::State) -> ControllerPoll<G::Move> {
        if game.rules() != self.game.rules() {
            return ControllerPoll::Failed(ControllerError::Internal(
                "the AI was built for a game with different rules".to_owned(),
            ));
        }
        if game.outcome(state).is_some() {
            return ControllerPoll::Failed(ControllerError::Internal(
                "the AI was asked to move in a finished game".to_owned(),
            ));
        }
        let viewer = game.current_player(state);
        let view = game.view(state, viewer);
        if self
            .thinking
            .as_ref()
            .is_some_and(|t| t.viewer != viewer || t.view != view)
        {
            self.cancel();
        }
        let Some(thinking) = &self.thinking else {
            return self.start(viewer, view);
        };
        match thinking.task.try_finish() {
            Poll::Pending => ControllerPoll::Pending,
            Poll::Done(searcher, result) => {
                self.searcher = Some(searcher);
                self.thinking = None;
                let best = result.best_move.clone();
                self.last_result = Some(result);
                match best {
                    // The referee's check: the move must be legal in the true state.
                    Some(mv) if game.is_legal(state, &mv) => ControllerPoll::Ready(mv),
                    _ => ControllerPoll::Failed(ControllerError::Internal(
                        "the AI search returned no legal move".to_owned(),
                    )),
                }
            }
            Poll::Lost => {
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

    use tabletop_core::Game;

    use super::*;
    use crate::test_game::{ShellEvaluator, ShellGame, ShellMove, ShellState};
    use crate::{Recall, SearchConfig, SearchLimits};

    fn controller() -> DeterminizedController<ShellGame, ShellEvaluator> {
        DeterminizedController::new(
            Arc::new(ShellGame::cups(3)),
            ShellEvaluator,
            DeterminizedConfig {
                samples: 16,
                search: SearchConfig {
                    limits: SearchLimits::depth(2),
                    tt_bytes: 1 << 16,
                    seed: Some(11),
                    ..SearchConfig::default()
                },
                recall: Recall::Perfect,
            },
        )
    }

    fn poll_until_ready(
        ai: &mut DeterminizedController<ShellGame, ShellEvaluator>,
        game: &ShellGame,
        state: &ShellState,
    ) -> ShellMove {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match ai.poll(game, state) {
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
    fn answers_from_the_view_through_the_background_thread() {
        let game = ShellGame::cups(3);
        let mut ai = controller();
        let hidden = ShellState::new(2, false);
        assert_eq!(ai.poll(&game, &hidden), ControllerPoll::Pending);
        assert!(ai.is_thinking());
        // The true state holds the coin under cup 2, but the view does not show it.
        assert_eq!(poll_until_ready(&mut ai, &game, &hidden), ShellMove::Pass);
        assert!(ai.last_result().is_some_and(|r| r.samples == 16));
        let shown = ShellState::new(2, true);
        assert_eq!(poll_until_ready(&mut ai, &game, &shown), ShellMove::Bet(2));
    }

    #[test]
    fn a_changed_view_restarts_the_search_and_cancel_starts_afresh() {
        let game = ShellGame::cups(3);
        let mut ai = controller();
        assert_eq!(
            ai.poll(&game, &ShellState::new(0, false)),
            ControllerPoll::Pending
        );
        let shown = ShellState::new(1, true);
        assert_eq!(poll_until_ready(&mut ai, &game, &shown), ShellMove::Bet(1));
        assert_eq!(ai.poll(&game, &shown), ControllerPoll::Pending);
        ai.cancel();
        assert!(!ai.is_thinking());
        assert_eq!(poll_until_ready(&mut ai, &game, &shown), ShellMove::Bet(1));
    }

    #[test]
    fn a_finished_game_or_other_rules_fail_cleanly() {
        let game = ShellGame::cups(3);
        let mut ai = controller();
        let over = game.apply(&ShellState::new(0, false), &ShellMove::Pass);
        assert!(matches!(ai.poll(&game, &over), ControllerPoll::Failed(_)));
        let other = ShellGame::cups(5);
        assert!(matches!(
            ai.poll(&other, &ShellState::new(0, false)),
            ControllerPoll::Failed(_)
        ));
    }
}
