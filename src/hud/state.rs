//! Authoritative key-lease state shared by key injection and the HUD.
//!
//! The reference count is not only a display concern: toggle, macro and hold may
//! all hold the same key, and only the last release may emit the OS key-up.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct HeldKey {
    pub label: String,
    pub age_ms: u64,
}

#[derive(Clone, Debug)]
pub struct LastKey {
    pub label: String,
    pub age_ms: u64,
}

#[derive(Clone, Debug, Default)]
pub struct KeySnapshot {
    pub held: Vec<HeldKey>,
    pub last: Option<LastKey>,
}

struct Held {
    count: u32,
    since: Instant,
}

struct KeyState {
    held: HashMap<String, Held>,
    last: Option<(String, Instant)>,
}

impl Default for KeyState {
    fn default() -> Self {
        Self {
            held: HashMap::new(),
            last: None,
        }
    }
}

fn state() -> &'static Mutex<KeyState> {
    static STATE: OnceLock<Mutex<KeyState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(KeyState::default()))
}

fn lock() -> std::sync::MutexGuard<'static, KeyState> {
    state().lock().unwrap_or_else(|e| e.into_inner())
}

/// Take a lease on `label`. Returns true on the 0 -> 1 transition, i.e. the
/// caller should emit the OS key-down.
pub(crate) fn acquire(label: &str) -> bool {
    let mut s = lock();
    match s.held.get_mut(label) {
        Some(h) => {
            h.count = h.count.saturating_add(1);
            false
        }
        None => {
            s.held.insert(
                label.to_string(),
                Held {
                    count: 1,
                    since: Instant::now(),
                },
            );
            true
        }
    }
}

/// Drop one lease. Returns true on the 1 -> 0 transition, i.e. the caller
/// should emit the OS key-up. An unknown key still returns true so legacy
/// callers that release without a tracked down keep working.
pub(crate) fn release(label: &str) -> bool {
    let mut s = lock();
    let Some(h) = s.held.get_mut(label) else {
        return true;
    };
    if h.count > 1 {
        h.count -= 1;
        false
    } else {
        s.held.remove(label);
        true
    }
}

pub(crate) fn set_last(label: &str) {
    lock().last = Some((label.to_string(), Instant::now()));
}

pub(crate) fn snapshot() -> KeySnapshot {
    let s = lock();
    let now = Instant::now();
    let mut held: Vec<HeldKey> = s
        .held
        .iter()
        .map(|(label, h)| HeldKey {
            label: label.clone(),
            age_ms: now.duration_since(h.since).as_millis() as u64,
        })
        .collect();
    held.sort_by(|a, b| b.age_ms.cmp(&a.age_ms).then(a.label.cmp(&b.label)));
    let last = s.last.as_ref().map(|(label, at)| LastKey {
        label: label.clone(),
        age_ms: now.duration_since(*at).as_millis() as u64,
    });
    KeySnapshot { held, last }
}

#[cfg(test)]
pub(crate) fn clear() {
    let mut s = lock();
    s.held.clear();
    s.last = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn refcount_releases_only_the_last_holder() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear();
        assert!(acquire("W"));
        assert!(!acquire("W"));
        assert!(!release("W"));
        assert!(release("W"));
        assert!(release("W"), "unknown release keeps the legacy key-up");
    }

    #[test]
    fn snapshot_reports_held_and_last() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear();
        acquire("CTRL");
        acquire("E");
        set_last("CTRL+E");
        let snap = snapshot();
        assert_eq!(snap.held.len(), 2);
        assert!(snap.held.iter().any(|k| k.label == "CTRL"));
        assert!(snap.held.iter().any(|k| k.label == "E"));
        assert_eq!(snap.last.as_ref().map(|l| l.label.as_str()), Some("CTRL+E"));
        release("E");
        release("CTRL");
    }
}
