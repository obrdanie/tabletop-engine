//! [`PlayerController`]: what drives each seat (a human, the AI or a remote peer).

use crate::{ControllerError, Game, PlayerId};

/// The answer of a controller when it is polled.
///
/// More answers may be added (claiming a draw, for example), so a program that polls controllers
/// itself needs a wildcard arm: treat an answer it does not know as a failed controller.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum ControllerPoll<M> {
    /// No decision yet; poll again next frame.
    Pending,
    /// The controller wants to play this move. The session validates it before applying it.
    Ready(M),
    /// The player resigns.
    Resign,
    /// The controller cannot continue (a peer disconnected, an AI worker died).
    Failed(ControllerError),
}

/// Drives one seat. Human, AI and Remote seats all implement this trait, so local play,
/// singleplayer and netplay are one system.
///
/// A session polls the controller of the player to move once per frame. Controllers never
/// block: slow work (AI search, network reads) runs elsewhere and its result is collected by
/// a later poll. Whatever a controller returns, the session checks it with
/// [`Game::try_apply`] before it touches the game.
pub trait PlayerController<G: Game> {
    /// Asks for a decision in `state`, where it is this controller's turn. Must not block.
    fn poll(&mut self, game: &G, state: &G::State) -> ControllerPoll<G::Move>;

    /// Tells the controller that `mv` was played by `by` in position `before`, whoever made it.
    /// A remote controller uses this to send local moves to its peer. Does nothing by default.
    fn observe(&mut self, game: &G, before: &G::State, mv: &G::Move, by: PlayerId) {
        let _ = (game, before, mv, by);
    }

    /// Abandons any pending decision because the position changed underneath it (undo, new
    /// game). The next poll starts afresh from the state it is given.
    fn cancel(&mut self);
}
