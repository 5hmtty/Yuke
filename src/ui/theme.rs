//! Visual tokens and the egui style used by the whole window.
//!
//! Pages must take colours, radii and spacing from here; per-widget hard-coded
//! colours are what made the old UI drift.

use eframe::egui;
use std::sync::{OnceLock, RwLock};

pub const BG: egui::Color32 = egui::Color32::from_rgb(247, 248, 249);
pub const SIDEBAR_BG: egui::Color32 = egui::Color32::from_rgb(250, 250, 250);
pub const STATUS_BG: egui::Color32 = egui::Color32::from_rgb(244, 245, 246);
pub const SURFACE: egui::Color32 = egui::Color32::from_rgb(255, 255, 255);
pub const TEXT: egui::Color32 = egui::Color32::from_rgb(38, 38, 38);
pub const MUTED: egui::Color32 = egui::Color32::from_rgb(115, 115, 115);
pub const BORDER: egui::Color32 = egui::Color32::from_rgb(240, 240, 240);
pub const CONTROL_BORDER: egui::Color32 = egui::Color32::from_rgb(213, 218, 223);
pub const CONTROL_BORDER_HOVER: egui::Color32 = egui::Color32::from_rgb(191, 199, 208);
pub const DANGER_SOFT: egui::Color32 = egui::Color32::from_rgb(251, 239, 239);
pub const CONTROL_BG: egui::Color32 = egui::Color32::from_rgb(247, 248, 249);
pub const SUCCESS: egui::Color32 = egui::Color32::from_rgb(54, 151, 117);
pub const DANGER: egui::Color32 = egui::Color32::from_rgb(212, 106, 106);
pub const WARNING: egui::Color32 = egui::Color32::from_rgb(183, 121, 31);
pub const HOVER: egui::Color32 = egui::Color32::from_rgb(242, 243, 244);
pub const SECONDARY_BG: egui::Color32 = egui::Color32::from_rgb(241, 243, 245);
pub const SECONDARY_HOVER: egui::Color32 = egui::Color32::from_rgb(231, 234, 237);
pub const SECONDARY_PRESSED: egui::Color32 = egui::Color32::from_rgb(221, 226, 230);
pub const SELECTED: egui::Color32 = egui::Color32::from_rgb(240, 241, 242);
pub const FIELD_BG: egui::Color32 = egui::Color32::from_rgb(255, 255, 255);

pub const SIDEBAR_W: f32 = 184.0;
pub const PAGE_MARGIN: i8 = 20;
pub const RADIUS: u8 = 5;

#[derive(Clone, Copy)]
pub struct AccentColors {
    pub accent: egui::Color32,
    pub dark1: egui::Color32,
    pub dark2: egui::Color32,
    #[allow(dead_code)]
    pub light1: egui::Color32,
    #[allow(dead_code)]
    pub light2: egui::Color32,
    pub light3: egui::Color32,
}

fn color(rgb: [u8; 3]) -> egui::Color32 {
    egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2])
}

fn fallback_colors() -> AccentColors {
    let p = crate::accent::fallback();
    AccentColors {
        accent: color(p.accent),
        dark1: color(p.dark1),
        dark2: color(p.dark2),
        light1: color(p.light1),
        light2: color(p.light2),
        light3: color(p.light3),
    }
}

fn accents() -> &'static RwLock<AccentColors> {
    static ACCENTS: OnceLock<RwLock<AccentColors>> = OnceLock::new();
    ACCENTS.get_or_init(|| RwLock::new(fallback_colors()))
}

pub fn set_accent(p: crate::accent::AccentPalette) {
    let mut a = accents().write().unwrap_or_else(|e| e.into_inner());
    *a = AccentColors {
        accent: color(p.accent),
        dark1: color(p.dark1),
        dark2: color(p.dark2),
        light1: color(p.light1),
        light2: color(p.light2),
        light3: color(p.light3),
    };
}

fn current() -> AccentColors {
    *accents().read().unwrap_or_else(|e| e.into_inner())
}

pub fn accent() -> egui::Color32 {
    current().accent
}

pub fn accent_dark1() -> egui::Color32 {
    current().dark1
}

pub fn accent_dark2() -> egui::Color32 {
    current().dark2
}

#[allow(dead_code)]
pub fn accent_light1() -> egui::Color32 {
    current().light1
}

#[allow(dead_code)]
pub fn accent_light2() -> egui::Color32 {
    current().light2
}

pub fn accent_light3() -> egui::Color32 {
    current().light3
}

pub fn install(ctx: &egui::Context) {
    let accent = accent();
    let accent_light3 = accent_light3();
    let mut style = (*ctx.style()).clone();
    let v = &mut style.visuals;
    *v = egui::Visuals::light();
    v.panel_fill = BG;
    v.window_fill = SURFACE;
    v.extreme_bg_color = FIELD_BG;
    v.faint_bg_color = BG;
    v.override_text_color = None;
    v.hyperlink_color = accent;
    v.selection.bg_fill = accent_light3;
    v.selection.stroke = egui::Stroke::new(1.0, accent);
    v.window_stroke = egui::Stroke::new(1.0, CONTROL_BORDER);
    v.window_shadow = egui::epaint::Shadow::NONE;
    v.popup_shadow = egui::epaint::Shadow::NONE;
    v.window_corner_radius = egui::CornerRadius::same(8);

    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = egui::CornerRadius::same(RADIUS);
    }
    v.widgets.noninteractive.bg_fill = BG;
    v.widgets.noninteractive.weak_bg_fill = BG;
    v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, BORDER);
    // Body text (including text-edit contents) is the normal dark colour; muted text is
    // drawn explicitly through `ui.weak()` / explicit theme colours.
    v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, TEXT);

    v.widgets.inactive.bg_fill = SURFACE;
    v.widgets.inactive.weak_bg_fill = SURFACE;
    v.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, CONTROL_BORDER);
    v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, TEXT);

    v.widgets.hovered.bg_fill = HOVER;
    v.widgets.hovered.weak_bg_fill = HOVER;
    v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, CONTROL_BORDER_HOVER);
    v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, TEXT);

    v.widgets.active.bg_fill = SELECTED;
    v.widgets.active.weak_bg_fill = SELECTED;
    v.widgets.active.bg_stroke = egui::Stroke::new(1.0, accent);
    v.widgets.active.fg_stroke = egui::Stroke::new(1.0, TEXT);

    v.widgets.open.bg_fill = SURFACE;
    v.widgets.open.weak_bg_fill = SURFACE;
    v.widgets.open.bg_stroke = egui::Stroke::new(1.0, accent);
    v.widgets.open.fg_stroke = egui::Stroke::new(1.0, TEXT);

    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(10.0, 4.0);
    style.spacing.interact_size = egui::vec2(36.0, 28.0);
    style.spacing.icon_width = 14.0;
    style.spacing.icon_width_inner = 8.0;
    style.spacing.window_margin = egui::Margin::same(16);
    style.spacing.menu_margin = egui::Margin::same(8);
    style.text_styles = [
        (egui::TextStyle::Heading, egui::FontId::proportional(22.0)),
        (egui::TextStyle::Body, egui::FontId::proportional(14.0)),
        (egui::TextStyle::Button, egui::FontId::proportional(14.0)),
        (egui::TextStyle::Small, egui::FontId::proportional(12.0)),
        (egui::TextStyle::Monospace, egui::FontId::monospace(12.0)),
    ]
    .into();

    ctx.set_style(style);
}

pub fn page_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(SURFACE)
        .inner_margin(egui::Margin::symmetric(PAGE_MARGIN, 16))
}

pub fn sidebar_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(SIDEBAR_BG)
        .inner_margin(egui::Margin::symmetric(12, 16))
}

pub fn status_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(STATUS_BG)
        .inner_margin(egui::Margin::symmetric(16, 4))
}
