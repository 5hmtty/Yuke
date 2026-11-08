//! Key-state HUD: a small click-through overlay fed by key lease events.
//!
//! The window lives on its own thread and renders only when a key changes (or
//! while the "just pressed" key fades). It never touches the recognition engine.

pub(crate) mod state;

#[cfg(windows)]
mod renderer;
#[cfg(windows)]
mod window;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use anyhow::Result;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HudRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct HudConfig {
    pub opacity: f32,
    pub rect: Option<HudRect>,
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static EDIT: AtomicBool = AtomicBool::new(false);
static OPACITY_BITS: AtomicU32 = AtomicU32::new(f32::to_bits(0.72));

pub struct HudHandle {
    #[cfg(windows)]
    hwnd: isize,
    #[cfg(windows)]
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for HudHandle {
    fn drop(&mut self) {
        ENABLED.store(false, Ordering::SeqCst);
        EDIT.store(false, Ordering::SeqCst);
        #[cfg(windows)]
        window::shutdown(self.hwnd, self.thread.take());
    }
}

pub fn start(cfg: HudConfig) -> Result<HudHandle> {
    #[cfg(windows)]
    {
        if ENABLED.load(Ordering::SeqCst) {
            anyhow::bail!("HUD is already running");
        }
        OPACITY_BITS.store(f32::to_bits(cfg.opacity.clamp(0.2, 0.95)), Ordering::SeqCst);
        EDIT.store(false, Ordering::SeqCst);
        let (hwnd, thread) = window::spawn(cfg)?;
        ENABLED.store(true, Ordering::SeqCst);
        Ok(HudHandle {
            hwnd,
            thread: Some(thread),
        })
    }
    #[cfg(not(windows))]
    {
        let _ = cfg;
        anyhow::bail!("HUD is Windows-only")
    }
}

pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

pub fn set_edit_mode(edit: bool) {
    if !is_enabled() {
        return;
    }
    EDIT.store(edit, Ordering::SeqCst);
    #[cfg(windows)]
    window::post_edit_changed();
}

pub fn is_edit_mode() -> bool {
    EDIT.load(Ordering::Relaxed)
}

pub fn set_opacity(opacity: f32) {
    OPACITY_BITS.store(f32::to_bits(opacity.clamp(0.2, 0.95)), Ordering::SeqCst);
    notify_key_changed();
}

pub(crate) fn opacity() -> f32 {
    f32::from_bits(OPACITY_BITS.load(Ordering::Relaxed))
}

pub fn current_rect() -> Option<HudRect> {
    #[cfg(windows)]
    {
        window::current_rect()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Key-lease hooks used by `platform::keys`.
pub(crate) fn acquire_key(label: &str) -> bool {
    state::acquire(label)
}

pub(crate) fn release_key(label: &str) -> bool {
    state::release(label)
}

pub(crate) fn note_last(label: &str) {
    if is_enabled() {
        state::set_last(label);
        notify_key_changed();
    }
}

pub(crate) fn notify_key_changed() {
    if is_enabled() {
        #[cfg(windows)]
        window::post_key_changed();
    }
}
