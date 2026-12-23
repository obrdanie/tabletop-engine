//! [`SearchTask`]: a search running on a background thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};

use tabletop_core::Game;

use crate::{Evaluator, SearchResult, Searcher};

/// A finished search: the searcher handed back and its result.
pub type Finished<G, E> = (Box<Searcher<G, E>>, SearchResult<<G as Game>::Move>);

/// The answer of [`SearchTask::try_finish`].
pub enum TaskPoll<G: Game, E> {
    /// Still searching.
    Pending,
    /// Finished. The searcher is handed back so that its transposition table can be reused.
    Done(Box<Searcher<G, E>>, SearchResult<G::Move>),
    /// The worker thread ended without an answer (it panicked).
    Lost,
}

/// A search running on its own thread.
///
/// The thread owns the [`Searcher`] while it runs and hands it back with the result.
/// [`stop`](SearchTask::stop) makes the search return its best move so far within
/// milliseconds; dropping the task stops it too.
pub struct SearchTask<G: Game, E> {
    stop: Arc<AtomicBool>,
    receiver: Receiver<Finished<G, E>>,
}

impl<G: Game, E: Evaluator<G> + Send + 'static> SearchTask<G, E> {
    /// Starts searching `state` on a new thread.
    ///
    /// # Errors
    ///
    /// Returns the operating system's error if the thread cannot be created.
    pub fn spawn(
        searcher: Box<Searcher<G, E>>,
        game: Arc<G>,
        state: G::State,
    ) -> std::io::Result<Self> {
        Self::spawn_with(move || searcher, game, state)
    }

    /// Starts searching `state` on a new thread with the searcher `make` builds there.
    ///
    /// Building a searcher allocates and fills its transposition table (64 MiB at
    /// [`AiProfile::FULL_STRENGTH`](crate::AiProfile::FULL_STRENGTH)), which takes milliseconds; doing it on the
    /// worker thread keeps that work off the caller's (the UI's) thread.
    ///
    /// # Errors
    ///
    /// Returns the operating system's error if the thread cannot be created.
    pub fn spawn_with(
        make: impl FnOnce() -> Box<Searcher<G, E>> + Send + 'static,
        game: Arc<G>,
        state: G::State,
    ) -> std::io::Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let (sender, receiver) = mpsc::channel();
        let flag = Arc::clone(&stop);
        std::thread::Builder::new()
            .name("tabletop-ai search".to_owned())
            .spawn(move || {
                let mut searcher = make();
                let result = searcher.search(&game, &state, &flag);
                // The receiver may be gone if the task was dropped; nothing to do then.
                let _ = sender.send((searcher, result));
            })?;
        Ok(SearchTask { stop, receiver })
    }
}

impl<G: Game, E> SearchTask<G, E> {
    /// Asks the search to finish now with its best move so far. Does not wait.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Collects the result if the search has finished. Never blocks.
    pub fn try_finish(&self) -> TaskPoll<G, E> {
        match self.receiver.try_recv() {
            Ok((searcher, result)) => TaskPoll::Done(searcher, result),
            Err(TryRecvError::Empty) => TaskPoll::Pending,
            Err(TryRecvError::Disconnected) => TaskPoll::Lost,
        }
    }

    /// Blocks until the search finishes. `None` if the worker thread died.
    pub fn wait(self) -> Option<Finished<G, E>> {
        self.receiver.recv().ok()
    }
}

impl<G: Game, E> Drop for SearchTask<G, E> {
    fn drop(&mut self) {
        self.stop();
    }
}
