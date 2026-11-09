//! Windows system accent colour.
//!
//! The UI keeps a fixed neutral base palette and only takes the accent
//! (plus its darker variants) from Windows. `UISettings.ColorValuesChanged`
//! is watched on a background thread; the UI thread applies the new palette.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use windows::Foundation::TypedEventHandler;
use windows::Win32::System::WinRT::{RO_INIT_MULTITHREADED, RoInitialize};
use windows::UI::ViewManagement::{UIColorType, UISettings};
use windows::core::IInspectable;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccentPalette {
    pub accent: [u8; 3],
    pub dark1: [u8; 3],
    pub dark2: [u8; 3],
    pub light1: [u8; 3],
    pub light2: [u8; 3],
    pub light3: [u8; 3],
}

pub fn fallback() -> AccentPalette {
    AccentPalette {
        accent: [89, 123, 158],
        dark1: [73, 107, 141],
        dark2: [59, 88, 116],
        light1: [124, 153, 180],
        light2: [163, 184, 203],
        light3: [234, 240, 246],
    }
}

fn scale(c: [u8; 3], f: f32) -> [u8; 3] {
    [
        (c[0] as f32 * f).round().clamp(0.0, 255.0) as u8,
        (c[1] as f32 * f).round().clamp(0.0, 255.0) as u8,
        (c[2] as f32 * f).round().clamp(0.0, 255.0) as u8,
    ]
}

fn mix(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).round() as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).round() as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).round() as u8,
    ]
}

/// Palette for a user-picked accent colour. Light picks are darkened until white
/// primary-button text keeps enough contrast.
pub fn from_accent(rgb: [u8; 3]) -> AccentPalette {
    let mut accent = rgb;
    if contrast_with_white(accent) < 3.0 {
        accent = scale(accent, 0.82);
    }
    if contrast_with_white(accent) < 3.0 {
        accent = scale(accent, 0.72);
    }
    let white = [255, 255, 255];
    let dark1 = darker(scale(accent, 0.86), accent);
    let dark2 = darker(scale(accent, 0.70), dark1);
    AccentPalette {
        accent,
        dark1,
        dark2,
        light1: mix(accent, white, 0.30),
        light2: mix(accent, white, 0.52),
        light3: mix(accent, white, 0.92),
    }
}

fn rgb(color: windows::UI::Color) -> [u8; 3] {
    [color.R, color.G, color.B]
}

fn luminance(c: [u8; 3]) -> f32 {
    fn channel(v: u8) -> f32 {
        let s = v as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }
    0.2126 * channel(c[0]) + 0.7152 * channel(c[1]) + 0.0722 * channel(c[2])
}

fn contrast_with_white(c: [u8; 3]) -> f32 {
    1.05 / (luminance(c) + 0.05)
}

fn darker(a: [u8; 3], b: [u8; 3]) -> [u8; 3] {
    if luminance(a) <= luminance(b) { a } else { b }
}

fn debug(msg: &str) {
    if std::env::var_os("VIQ_ACCENT_DEBUG").is_some() {
        eprintln!("[accent] {msg}");
    }
}

fn read(settings: &UISettings) -> Option<AccentPalette> {
    let get = |t: UIColorType| settings.GetColorValue(t).ok().map(rgb);
    let fb = fallback();
    let dark1 = get(UIColorType::AccentDark1).unwrap_or(fb.dark1);
    let dark2 = get(UIColorType::AccentDark2).unwrap_or(fb.dark2);
    let mut accent = get(UIColorType::Accent)?;

    // White text on the primary button needs enough contrast. If the system
    // accent is very light, fall back to its darker palette entries.
    if contrast_with_white(accent) < 3.0 {
        accent = dark1;
    }
    if contrast_with_white(accent) < 3.0 {
        accent = dark2;
    }
    if contrast_with_white(accent) < 3.0 {
        accent = fb.accent;
    }

    let hover = darker(dark1, accent);
    let pressed = darker(dark2, hover);

    Some(AccentPalette {
        accent,
        dark1: hover,
        dark2: pressed,
        light1: get(UIColorType::AccentLight1).unwrap_or(fb.light1),
        light2: get(UIColorType::AccentLight2).unwrap_or(fb.light2),
        light3: get(UIColorType::AccentLight3).unwrap_or(fb.light3),
    })
}

pub struct Watcher {
    rx: Receiver<AccentPalette>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Watcher {
    /// Wait briefly for the initial palette so the first frame can use it.
    pub fn wait_initial(&self, timeout: Duration) -> Option<AccentPalette> {
        self.rx.recv_timeout(timeout).ok()
    }

    /// Drain pending changes and return the latest palette.
    pub fn changed(&self) -> Option<AccentPalette> {
        let mut last = None;
        while let Ok(p) = self.rx.try_recv() {
            last = Some(p);
        }
        last
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub fn start_watcher() -> Option<Watcher> {
    let (tx, rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();

    let thread = std::thread::Builder::new()
        .name("accent-watch".into())
        .spawn(move || {
            let hr = unsafe { RoInitialize(RO_INIT_MULTITHREADED) };
            debug(&format!("RoInitialize: {hr:?}"));
            let Ok(settings) = UISettings::new() else {
                debug("UISettings::new failed");
                return;
            };

            let (event_tx, event_rx) = mpsc::channel::<()>();
            let handler =
                TypedEventHandler::<UISettings, IInspectable>::new(move |_, _| {
                    let _ = event_tx.send(());
                    Ok(())
                });
            if let Some(p) = read(&settings) {
                debug(&format!("initial accent: {:02X}{:02X}{:02X}", p.accent[0], p.accent[1], p.accent[2]));
                let _ = tx.send(p);
            } else {
                debug("read accent failed");
            }

            let Ok(token) = settings.ColorValuesChanged(&handler) else {
                debug("ColorValuesChanged registration failed");
                return;
            };

            while !stop2.load(Ordering::Relaxed) {
                if event_rx.try_recv().is_ok() {
                    debug("ColorValuesChanged event");
                    if let Some(p) = read(&settings) {
                        debug(&format!("new accent: {:02X}{:02X}{:02X}", p.accent[0], p.accent[1], p.accent[2]));
                        if tx.send(p).is_err() {
                            break;
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(100));
            }

            let _ = settings.RemoveColorValuesChanged(token);
        })
        .ok()?;

    Some(Watcher {
        rx,
        stop,
        thread: Some(thread),
    })
}
