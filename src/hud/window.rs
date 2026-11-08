//! Raw Win32 layered window for the key HUD.
//!
//! Window/present plumbing is adapted from keycast-rs (MIT, Copyright (c) 2026
//! yef), trimmed to a single keycap layout and the Yuke key-lease source. The
//! window is intentionally not created through winit: eframe already owns an
//! event loop, so the HUD owns a tiny thread and a message-only-ish popup window.

#![allow(unsafe_op_in_unsafe_fn)]

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result};
use tiny_skia::Pixmap;
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
    CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, HBITMAP,
    HDC, HGDIOBJ, ReleaseDC, SelectObject,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::GetDpiForWindow;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{ReleaseCapture, SetCapture};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GWL_EXSTYLE, GetCursorPos,
    GetMessageW, GetSystemMetrics, GetWindowLongPtrW, GetWindowRect, HWND_TOPMOST, IDC_ARROW,
    IDC_SIZEALL, IDC_SIZENESW, IDC_SIZENS, IDC_SIZENWSE, IDC_SIZEWE, IsWindowVisible, KillTimer,
    LoadCursorW, MSG, PostMessageW, PostQuitMessage, RegisterClassW, SW_HIDE, SW_SHOWNOACTIVATE,
    SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW, SetCursor, SetTimer,
    SetWindowLongPtrW, SetWindowPos, ShowWindow, TranslateMessage, ULW_ALPHA, UpdateLayeredWindow,
    WM_APP, WM_CLOSE, WM_DESTROY, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_SETCURSOR,
    WM_TIMER, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_EX_TRANSPARENT, WS_POPUP,
};

use crate::hud::renderer::HudRenderer;
use crate::hud::{HudConfig, HudRect, state};

const CLASS_NAME: &str = "YukeKeyHud";
const WM_APP_KEY: u32 = WM_APP + 1;
const WM_APP_EDIT: u32 = WM_APP + 2;
const TIMER_FADE: usize = 1;
const WAKE_TIMEOUT_MS: u64 = 16;
const MIN_W: i32 = 160;
const MIN_H: i32 = 56;

static HWND_ATOMIC: AtomicIsize = AtomicIsize::new(0);
static WAKE_PENDING: AtomicBool = AtomicBool::new(false);
static CURRENT_RECT: Mutex<Option<HudRect>> = Mutex::new(None);

thread_local! {
    static HUD: RefCell<Option<HudWindow>> = const { RefCell::new(None) };
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn hud_debug_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VIQ_HUD_DEBUG")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

pub(crate) fn spawn(cfg: HudConfig) -> Result<(isize, JoinHandle<()>)> {
    let (tx, rx) = mpsc::channel::<Result<isize, String>>();
    let thread = std::thread::Builder::new()
        .name("yuke-hud".into())
        .spawn(move || {
            let tx2 = tx.clone();
            if let Err(e) = run(cfg, tx) {
                let _ = tx2.send(Err(format!("{e:#}")));
            }
        })
        .context("failed to spawn the HUD thread")?;
    match rx.recv_timeout(Duration::from_secs(3)) {
        Ok(Ok(hwnd)) => Ok((hwnd, thread)),
        Ok(Err(e)) => {
            let _ = thread.join();
            anyhow::bail!("HUD window creation failed: {e}")
        }
        Err(e) => {
            let _ = thread.join();
            anyhow::bail!("HUD window did not become ready: {e}")
        }
    }
}

pub(crate) fn post_key_changed() {
    if !crate::hud::is_enabled() {
        return;
    }
    let hwnd = HWND_ATOMIC.load(Ordering::SeqCst) as HWND;
    if hwnd.is_null() {
        return;
    }
    if !WAKE_PENDING.swap(true, Ordering::SeqCst) {
        unsafe {
            PostMessageW(hwnd, WM_APP_KEY, 0, 0);
        }
    }
}

pub(crate) fn post_edit_changed() {
    let hwnd = HWND_ATOMIC.load(Ordering::SeqCst) as HWND;
    if hwnd.is_null() {
        return;
    }
    unsafe {
        PostMessageW(hwnd, WM_APP_EDIT, 0, 0);
    }
}

pub(crate) fn current_rect() -> Option<HudRect> {
    *CURRENT_RECT.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn shutdown(hwnd: isize, thread: Option<JoinHandle<()>>) {
    if hwnd != 0 {
        unsafe {
            PostMessageW(hwnd as HWND, WM_CLOSE, 0, 0);
        }
    }
    if let Some(t) = thread {
        let _ = t.join();
    }
}

fn run(cfg: HudConfig, ready: mpsc::Sender<Result<isize, String>>) -> Result<()> {
    WAKE_PENDING.store(false, Ordering::SeqCst);
    unsafe {
        let hinstance = GetModuleHandleW(std::ptr::null());
        let class = wide(CLASS_NAME);
        let mut wc: WNDCLASSW = std::mem::zeroed();
        wc.style = 0;
        wc.lpfnWndProc = Some(window_proc);
        wc.hInstance = hinstance;
        wc.hCursor = LoadCursorW(std::ptr::null_mut(), IDC_ARROW);
        wc.lpszClassName = class.as_ptr();
        // Failure here usually means the class is already registered by this
        // process; CreateWindowExW still succeeds in that case.
        let _ = RegisterClassW(&wc);

        let scale = 1.0f32;
        let (x, y, w, h) = initial_rect(cfg.rect, scale);
        let title = wide("Yuke HUD");
        let hwnd = CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            class.as_ptr(),
            title.as_ptr(),
            WS_POPUP,
            x,
            y,
            w,
            h,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hinstance,
            std::ptr::null(),
        );
        if hwnd.is_null() {
            let _ = ready.send(Err("CreateWindowExW returned NULL".into()));
            anyhow::bail!("CreateWindowExW failed");
        }
        HWND_ATOMIC.store(hwnd as isize, Ordering::SeqCst);

        let mut window = match HudWindow::new(hwnd, cfg) {
            Ok(w) => w,
            Err(e) => {
                DestroyWindow(hwnd);
                HWND_ATOMIC.store(0, Ordering::SeqCst);
                let _ = ready.send(Err(format!("{e:#}")));
                return Err(e);
            }
        };
        window.render();
        HUD.with(|cell| *cell.borrow_mut() = Some(window));
        let _ = ready.send(Ok(hwnd as isize));

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        HUD.with(|cell| cell.borrow_mut().take());
        HWND_ATOMIC.store(0, Ordering::SeqCst);
        WAKE_PENDING.store(false, Ordering::SeqCst);
    }
    Ok(())
}

fn initial_rect(saved: Option<HudRect>, scale: f32) -> (i32, i32, i32, i32) {
    let screen_w = unsafe { GetSystemMetrics(0) };
    let screen_h = unsafe { GetSystemMetrics(1) };
    let (x, y, w, h) = match saved {
        Some(r) => (r.x, r.y, r.w, r.h),
        None => {
            let w = 360.0;
            let h = 72.0;
            (
                (screen_w as f32 / scale - w) / 2.0,
                (screen_h as f32 / scale - h) / 2.0,
                w,
                h,
            )
        }
    };
    let w = (w * scale).max(MIN_W as f32 * scale).round() as i32;
    let h = (h * scale).max(MIN_H as f32 * scale).round() as i32;
    let x = ((x * scale).round() as i32).clamp(0, (screen_w - w).max(0));
    let y = ((y * scale).round() as i32).clamp(0, (screen_h - h).max(0));
    (x, y, w, h)
}

unsafe extern "system" fn window_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_APP_KEY => {
            WAKE_PENDING.store(false, Ordering::SeqCst);
            HUD.with(|cell| {
                if let Some(w) = cell.borrow_mut().as_mut() {
                    w.render();
                }
            });
            0
        }
        WM_APP_EDIT => {
            HUD.with(|cell| {
                if let Some(w) = cell.borrow_mut().as_mut() {
                    w.apply_edit_mode();
                }
            });
            0
        }
        WM_TIMER => {
            HUD.with(|cell| {
                if let Some(w) = cell.borrow_mut().as_mut() {
                    w.render();
                }
            });
            0
        }
        WM_LBUTTONDOWN => {
            HUD.with(|cell| {
                if let Some(w) = cell.borrow_mut().as_mut() {
                    w.begin_drag();
                }
            });
            0
        }
        WM_MOUSEMOVE => {
            HUD.with(|cell| {
                if let Some(w) = cell.borrow_mut().as_mut() {
                    w.drag_to();
                }
            });
            0
        }
        WM_LBUTTONUP => {
            HUD.with(|cell| {
                if let Some(w) = cell.borrow_mut().as_mut() {
                    w.end_drag();
                }
            });
            0
        }
        WM_SETCURSOR => {
            HUD.with(|cell| {
                if let Some(w) = cell.borrow_mut().as_mut() {
                    w.apply_cursor();
                }
            });
            1
        }
        WM_CLOSE => {
            DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Zone {
    Move,
    N,
    S,
    E,
    W,
    Ne,
    Nw,
    Se,
    Sw,
}

struct DragState {
    start_cursor: POINT,
    start_rect: HudRect,
    zone: Zone,
}

struct HudWindow {
    hwnd: HWND,
    layered: LayeredWindow,
    renderer: HudRenderer,
    rect: HudRect,
    scale: f32,
    visible: bool,
    drag: Option<DragState>,
}

impl HudWindow {
    fn new(hwnd: HWND, cfg: HudConfig) -> Result<Self> {
        let scale = unsafe { GetDpiForWindow(hwnd) }.max(96) as f32 / 96.0;
        let (x, y, w, h) = initial_rect(cfg.rect, scale);
        let rect = HudRect {
            x: x as f32,
            y: y as f32,
            w: w as f32,
            h: h as f32,
        };
        let layered = unsafe { LayeredWindow::new(hwnd, w, h)? };
        let renderer = HudRenderer::new(w as u32, h as u32, scale)?;
        sync_rect(rect, scale);
        unsafe {
            SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                x,
                y,
                w,
                h,
                SWP_NOACTIVATE | SWP_FRAMECHANGED,
            );
            ShowWindow(hwnd, SW_HIDE);
        }
        Ok(Self {
            hwnd,
            layered,
            renderer,
            rect,
            scale,
            visible: false,
            drag: None,
        })
    }

    fn render(&mut self) {
        let snap = state::snapshot();
        let edit = crate::hud::is_edit_mode();
        let pix = self.renderer.render(&snap, crate::hud::opacity(), edit);
        let last_alive = snap.last.as_ref().is_some_and(|l| l.age_ms <= 800 + 250);
        let has_content = !snap.held.is_empty() || last_alive || edit;
        if !has_content {
            if self.visible {
                unsafe { ShowWindow(self.hwnd, SW_HIDE) };
                self.visible = false;
            }
            unsafe { KillTimer(self.hwnd, TIMER_FADE) };
            return;
        }
        let ok = unsafe {
            self.layered
                .present(pix, self.rect.x as i32, self.rect.y as i32)
        };
        if hud_debug_on() {
            let opaque = pix.pixels().iter().filter(|p| p.alpha() > 0).count();
            let mut wr: RECT = unsafe { std::mem::zeroed() };
            unsafe { GetWindowRect(self.hwnd, &mut wr) };
            let vis = unsafe { IsWindowVisible(self.hwnd) } != 0;
            eprintln!(
                "[hud] render rect=({:.0},{:.0},{:.0},{:.0}) win=({},{},{},{}) vis={} held={} last={} edit={} opaque={} present={}",
                self.rect.x,
                self.rect.y,
                self.rect.w,
                self.rect.h,
                wr.left,
                wr.top,
                wr.right - wr.left,
                wr.bottom - wr.top,
                vis,
                snap.held.len(),
                last_alive,
                edit,
                opaque,
                ok
            );
        }
        if !self.visible {
            unsafe {
                ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
                SetWindowPos(
                    self.hwnd,
                    HWND_TOPMOST,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
            }
            self.visible = true;
        }
        if last_alive {
            unsafe { SetTimer(self.hwnd, TIMER_FADE, WAKE_TIMEOUT_MS as u32, None) };
        } else {
            unsafe { KillTimer(self.hwnd, TIMER_FADE) };
        }
    }

    fn apply_edit_mode(&mut self) {
        let edit = crate::hud::is_edit_mode();
        if !edit && self.drag.is_some() {
            unsafe { ReleaseCapture() };
            self.drag = None;
        }
        let ex = unsafe { GetWindowLongPtrW(self.hwnd, GWL_EXSTYLE) } as u32;
        let ex = if edit {
            ex & !WS_EX_TRANSPARENT
        } else {
            ex | WS_EX_TRANSPARENT
        };
        unsafe {
            SetWindowLongPtrW(self.hwnd, GWL_EXSTYLE, ex as isize);
            SetWindowPos(
                self.hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            );
        }
        self.apply_cursor();
        self.render();
    }

    fn zone(&self, pt: POINT) -> Zone {
        let m = (8.0 * self.scale).max(4.0) as i32;
        let left = pt.x < self.rect.x as i32 + m;
        let right = pt.x >= self.rect.x as i32 + self.rect.w as i32 - m;
        let top = pt.y < self.rect.y as i32 + m;
        let bottom = pt.y >= self.rect.y as i32 + self.rect.h as i32 - m;
        match (left, right, top, bottom) {
            (true, _, true, _) => Zone::Nw,
            (_, true, true, _) => Zone::Ne,
            (true, _, _, true) => Zone::Sw,
            (_, true, _, true) => Zone::Se,
            (true, _, _, _) => Zone::W,
            (_, true, _, _) => Zone::E,
            (_, _, true, _) => Zone::N,
            (_, _, _, true) => Zone::S,
            _ => Zone::Move,
        }
    }

    fn apply_cursor(&self) {
        let id = if !crate::hud::is_edit_mode() {
            IDC_ARROW
        } else {
            let mut pt = POINT { x: 0, y: 0 };
            unsafe { GetCursorPos(&mut pt) };
            match self.zone(pt) {
                Zone::Move => IDC_SIZEALL,
                Zone::N | Zone::S => IDC_SIZENS,
                Zone::E | Zone::W => IDC_SIZEWE,
                Zone::Nw | Zone::Se => IDC_SIZENWSE,
                Zone::Ne | Zone::Sw => IDC_SIZENESW,
            }
        };
        let cursor = unsafe { LoadCursorW(std::ptr::null_mut(), id) };
        if !cursor.is_null() {
            unsafe { SetCursor(cursor) };
        }
    }

    fn begin_drag(&mut self) {
        if !crate::hud::is_edit_mode() {
            return;
        }
        let mut pt = POINT { x: 0, y: 0 };
        unsafe {
            GetCursorPos(&mut pt);
            SetCapture(self.hwnd);
        }
        self.drag = Some(DragState {
            start_cursor: pt,
            start_rect: self.rect,
            zone: self.zone(pt),
        });
    }

    fn drag_to(&mut self) {
        let Some(drag) = self.drag.as_ref() else {
            return;
        };
        let mut pt = POINT { x: 0, y: 0 };
        unsafe { GetCursorPos(&mut pt) };
        let dx = pt.x - drag.start_cursor.x;
        let dy = pt.y - drag.start_cursor.y;
        let mut r = drag.start_rect;
        let min_w = MIN_W as f32 * self.scale;
        let min_h = MIN_H as f32 * self.scale;
        match drag.zone {
            Zone::Move => {
                r.x += dx as f32;
                r.y += dy as f32;
            }
            Zone::N => {
                r.y += dy as f32;
                r.h -= dy as f32;
            }
            Zone::S => r.h += dy as f32,
            Zone::W => {
                r.x += dx as f32;
                r.w -= dx as f32;
            }
            Zone::E => r.w += dx as f32,
            Zone::Nw => {
                r.x += dx as f32;
                r.y += dy as f32;
                r.w -= dx as f32;
                r.h -= dy as f32;
            }
            Zone::Ne => {
                r.y += dy as f32;
                r.w += dx as f32;
                r.h -= dy as f32;
            }
            Zone::Sw => {
                r.x += dx as f32;
                r.w -= dx as f32;
                r.h += dy as f32;
            }
            Zone::Se => {
                r.w += dx as f32;
                r.h += dy as f32;
            }
        }
        if r.w < min_w {
            if matches!(drag.zone, Zone::W | Zone::Nw | Zone::Sw) {
                r.x = drag.start_rect.x + drag.start_rect.w - min_w;
            }
            r.w = min_w;
        }
        if r.h < min_h {
            if matches!(drag.zone, Zone::N | Zone::Nw | Zone::Ne) {
                r.y = drag.start_rect.y + drag.start_rect.h - min_h;
            }
            r.h = min_h;
        }
        let screen_w = unsafe { GetSystemMetrics(0) } as f32;
        let screen_h = unsafe { GetSystemMetrics(1) } as f32;
        r.x = r.x.clamp(-r.w + 40.0, screen_w - 40.0);
        r.y = r.y.clamp(0.0, screen_h - 40.0);

        let resized = r.w as i32 != self.rect.w as i32 || r.h as i32 != self.rect.h as i32;
        self.rect = r;
        if resized {
            let w = r.w.max(min_w) as i32;
            let h = r.h.max(min_h) as i32;
            if let Ok(layered) = unsafe { LayeredWindow::new(self.hwnd, w, h) } {
                self.layered = layered;
            }
            let _ = self.renderer.resize(w as u32, h as u32, self.scale);
            unsafe {
                SetWindowPos(
                    self.hwnd,
                    HWND_TOPMOST,
                    r.x as i32,
                    r.y as i32,
                    w,
                    h,
                    SWP_NOACTIVATE,
                );
            }
        }
        sync_rect(self.rect, self.scale);
        self.apply_cursor();
        self.render();
    }

    fn end_drag(&mut self) {
        if self.drag.is_some() {
            unsafe { ReleaseCapture() };
            self.drag = None;
            sync_rect(self.rect, self.scale);
            self.render();
        }
    }
}

fn sync_rect(rect: HudRect, scale: f32) {
    let logical = HudRect {
        x: rect.x / scale,
        y: rect.y / scale,
        w: rect.w / scale,
        h: rect.h / scale,
    };
    *CURRENT_RECT.lock().unwrap_or_else(|e| e.into_inner()) = Some(logical);
}

struct LayeredWindow {
    hwnd: HWND,
    mem_dc: HDC,
    bitmap: HBITMAP,
    old_obj: HGDIOBJ,
    bits: *mut u8,
    width: i32,
    height: i32,
}

impl LayeredWindow {
    unsafe fn new(hwnd: HWND, width: i32, height: i32) -> Result<Self> {
        let width = width.max(1);
        let height = height.max(1);
        let screen_dc = unsafe { GetDC(std::ptr::null_mut()) };
        if screen_dc.is_null() {
            anyhow::bail!("GetDC(NULL) failed");
        }
        let mem_dc = unsafe { CreateCompatibleDC(screen_dc) };
        unsafe { ReleaseDC(std::ptr::null_mut(), screen_dc) };
        if mem_dc.is_null() {
            anyhow::bail!("CreateCompatibleDC failed");
        }

        let mut info: BITMAPINFO = unsafe { std::mem::zeroed() };
        info.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
        info.bmiHeader.biWidth = width;
        info.bmiHeader.biHeight = -height;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        info.bmiHeader.biCompression = BI_RGB;

        let mut bits: *mut c_void = std::ptr::null_mut();
        let bitmap = unsafe {
            CreateDIBSection(
                mem_dc,
                &info,
                DIB_RGB_COLORS,
                &mut bits,
                std::ptr::null_mut(),
                0,
            )
        };
        if bitmap.is_null() || bits.is_null() {
            unsafe { DeleteDC(mem_dc) };
            anyhow::bail!("CreateDIBSection failed");
        }
        let old_obj = unsafe { SelectObject(mem_dc, bitmap as HGDIOBJ) };
        Ok(Self {
            hwnd,
            mem_dc,
            bitmap,
            old_obj,
            bits: bits as *mut u8,
            width,
            height,
        })
    }

    unsafe fn present(&self, pixmap: &Pixmap, x: i32, y: i32) -> bool {
        if pixmap.width() as i32 != self.width || pixmap.height() as i32 != self.height {
            return false;
        }
        let src = pixmap.data();
        let pixel_count = (self.width * self.height) as usize;
        let dst = unsafe { std::slice::from_raw_parts_mut(self.bits, pixel_count * 4) };
        for i in 0..pixel_count {
            let o = i * 4;
            dst[o] = src[o + 2];
            dst[o + 1] = src[o + 1];
            dst[o + 2] = src[o];
            dst[o + 3] = src[o + 3];
        }
        if hud_debug_on() {
            let nonzero = dst.chunks_exact(4).filter(|p| p[3] > 0).count();
            eprintln!("[hud] present dib_alpha={nonzero} bytes={}", dst.len());
        }
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        let dst_pos = POINT { x, y };
        let size = SIZE {
            cx: self.width,
            cy: self.height,
        };
        let src_pos = POINT { x: 0, y: 0 };
        unsafe {
            UpdateLayeredWindow(
                self.hwnd,
                std::ptr::null_mut(),
                &dst_pos,
                &size,
                self.mem_dc,
                &src_pos,
                0,
                &blend,
                ULW_ALPHA,
            ) != 0
        }
    }
}

impl Drop for LayeredWindow {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.mem_dc, self.old_obj);
            DeleteObject(self.bitmap as HGDIOBJ);
            DeleteDC(self.mem_dc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "creates a real overlay window; run manually"]
    fn window_lifecycle_smoke() {
        let h = crate::hud::start(HudConfig {
            opacity: 0.72,
            rect: None,
        })
        .expect("HUD start");
        crate::hud::state::acquire("W");
        crate::hud::state::set_last("W");
        crate::hud::notify_key_changed();
        let hold_ms = std::env::var("HUD_SMOKE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(300);
        std::thread::sleep(Duration::from_millis(hold_ms));
        assert!(crate::hud::current_rect().is_some());
        crate::hud::set_edit_mode(true);
        std::thread::sleep(Duration::from_millis(100));
        crate::hud::set_edit_mode(false);
        crate::hud::state::release("W");
        drop(h);
    }
}
