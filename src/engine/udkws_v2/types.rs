/// One v2 trigger (a local peak accepted by the decision layer).
#[derive(Clone, Debug)]
pub struct Trigger {
    pub start_sec: f32,
    pub end_sec: f32,
    pub cmd: String,
    pub score: f64,
    /// 10 ms frame number of the peak (pf).
    pub t: usize,
}

/// Which decision path owns a command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// Syllable-nucleus counting (tap / toggle / macro).
    Nuclei,
    /// Frame-level sustained-hold matcher (hold / repeat-press).
    Hold,
}

/// A hold edge emitted by the frame-level route. `down` is a key-down edge;
/// otherwise it is a release. `t` is the 10 ms frame of the row that decided it.
#[derive(Clone, Debug)]
pub struct HoldEvent {
    pub cmd: String,
    pub down: bool,
    pub score: f64,
    pub t: usize,
    pub reason: &'static str,
}
