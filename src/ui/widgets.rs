//! Small shared widgets for the desktop layout.

use super::theme;
use crate::i18n_keys::k;
use crate::lang::t;
use eframe::egui;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NavIcon {
    Home,
    Mapping,
    Settings,
    Info,
}

pub fn nav_item(
    ui: &mut egui::Ui,
    selected: bool,
    label: &str,
    icon: NavIcon,
    collapsed: bool,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), 36.0),
        egui::Sense::click(),
    );
    let bg = if selected {
        theme::SELECTED
    } else if resp.hovered() {
        theme::HOVER
    } else {
        egui::Color32::TRANSPARENT
    };
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(theme::RADIUS), bg);
    if selected {
        ui.painter().rect_filled(
            egui::Rect::from_min_size(
                egui::pos2(rect.left(), rect.center().y - 8.0),
                egui::vec2(2.0, 16.0),
            ),
            egui::CornerRadius::same(1),
            theme::accent(),
        );
    }

    let icon_center = if collapsed {
        rect.center()
    } else {
        egui::pos2(rect.left() + 20.0, rect.center().y)
    };
    draw_nav_icon(ui.painter(), icon_center, icon, theme::TEXT);
    if !collapsed {
        ui.painter().text(
            egui::pos2(rect.left() + 38.0, rect.center().y),
            egui::Align2::LEFT_CENTER,
            label,
            egui::FontId::proportional(14.0),
            theme::TEXT,
        );
    }
    if collapsed {
        resp.on_hover_text(label)
    } else {
        resp
    }
}

fn draw_nav_icon(
    painter: &egui::Painter,
    c: egui::Pos2,
    icon: NavIcon,
    color: egui::Color32,
) {
    let p = |x: f32, y: f32| egui::pos2(c.x + x, c.y + y);
    let stroke = egui::Stroke::new(1.5, color);
    match icon {
        NavIcon::Home => {
            painter.line_segment([p(-7.0, -1.0), p(0.0, -8.0)], stroke);
            painter.line_segment([p(0.0, -8.0), p(7.0, -1.0)], stroke);
            painter.rect_stroke(
                egui::Rect::from_min_max(p(-5.0, -1.0), p(5.0, 7.0)),
                egui::CornerRadius::same(1),
                egui::Stroke::new(1.3, color),
                egui::StrokeKind::Inside,
            );
        }
        NavIcon::Mapping => {
            for i in -1..=1 {
                let y = i as f32 * 5.0;
                painter.line_segment([p(-7.0, y), p(7.0, y)], stroke);
                painter.circle_filled(p(-7.0, y), 1.5, color);
            }
        }
        NavIcon::Settings => {
            for (y, kx) in [(-5.0, 2.0), (0.0, -3.0), (5.0, 4.0)] {
                painter.line_segment([p(-7.0, y), p(7.0, y)], stroke);
                painter.circle_filled(p(kx, y), 1.8, color);
            }
        }
        NavIcon::Info => {
            painter.circle_stroke(c, 7.0, stroke);
            painter.line_segment([p(0.0, -2.5), p(0.0, 3.5)], stroke);
            painter.circle_filled(p(0.0, -4.8), 1.1, color);
        }
    }
}

pub fn collapse_button(ui: &mut egui::Ui, collapsed: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(24.0, 24.0),
        egui::Sense::click(),
    );
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    let color = if resp.hovered() {
        theme::TEXT
    } else {
        theme::MUTED
    };
    let c = rect.center();
    let dir = if collapsed { 1.0 } else { -1.0 };
    let stroke = egui::Stroke::new(1.6, color);
    ui.painter().line_segment(
        [
            egui::pos2(c.x - 3.0 * dir, c.y - 5.0),
            egui::pos2(c.x + 2.0 * dir, c.y),
        ],
        stroke,
    );
    ui.painter().line_segment(
        [
            egui::pos2(c.x + 2.0 * dir, c.y),
            egui::pos2(c.x - 3.0 * dir, c.y + 5.0),
        ],
        stroke,
    );
    resp.on_hover_text(if collapsed {
        t(k::UI_SIDEBAR_EXPAND)
    } else {
        t(k::UI_SIDEBAR_COLLAPSE)
    })
}

pub fn page_header(
    ui: &mut egui::Ui,
    title: impl AsRef<str>,
    subtitle: impl AsRef<str>,
    right: impl FnOnce(&mut egui::Ui),
) {
    page_header_sized(ui, title, subtitle, 18.0, right);
}

pub fn page_header_home(
    ui: &mut egui::Ui,
    title: impl AsRef<str>,
    subtitle: impl AsRef<str>,
    right: impl FnOnce(&mut egui::Ui),
) {
    page_header_sized(ui, title, subtitle, 20.0, right);
}

fn page_header_sized(
    ui: &mut egui::Ui,
    title: impl AsRef<str>,
    subtitle: impl AsRef<str>,
    title_size: f32,
    right: impl FnOnce(&mut egui::Ui),
) {
    let title = title.as_ref();
    let subtitle = subtitle.as_ref();
    // Keep the header to one compact row; long detail text drops below.
    let inline = subtitle.chars().count() <= 48;
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(title)
                .size(title_size)
                .strong()
                .color(theme::TEXT),
        );
        if inline && !subtitle.is_empty() {
            ui.add_space(8.0);
            ui.label(egui::RichText::new(subtitle).size(12.0).color(theme::MUTED));
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), right);
    });
    if !inline && !subtitle.is_empty() {
        ui.label(egui::RichText::new(subtitle).size(12.0).color(theme::MUTED));
    }
    ui.add_space(8.0);
}

pub fn status_dot(ui: &mut egui::Ui, color: egui::Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 5.0, color);
}

pub fn text_link(ui: &mut egui::Ui, text: &str) -> egui::Response {
    ui.add(
        egui::Label::new(
            egui::RichText::new(text)
                .size(12.0)
                .color(theme::accent()),
        )
        .sense(egui::Sense::click()),
    )
    .on_hover_cursor(egui::CursorIcon::PointingHand)
}

pub fn switch_only(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(32.0, 18.0),
        egui::Sense::click(),
    );
    let mut resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    let t = ui.ctx().animate_bool_with_time(resp.id, *on, 0.12);
    let blend = |a: u8, b: u8| (a as f32 + (b as f32 - a as f32) * t) as u8;
    let bg = egui::Color32::from_rgb(
        blend(theme::CONTROL_BORDER.r(), theme::accent().r()),
        blend(theme::CONTROL_BORDER.g(), theme::accent().g()),
        blend(theme::CONTROL_BORDER.b(), theme::accent().b()),
    );
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(9), bg);
    let knob_x = rect.left() + 9.0 + (rect.width() - 18.0) * t;
    ui.painter().circle_filled(
        egui::pos2(knob_x, rect.center().y),
        7.0,
        egui::Color32::WHITE,
    );
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    resp
}

pub fn switch_inline(ui: &mut egui::Ui, on: &mut bool, label: &str) -> egui::Response {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(label)
                .size(13.0)
                .color(theme::TEXT),
        );
        ui.add_space(6.0);
        switch_only(ui, on)
    })
    .inner
}

pub fn checkbox(ui: &mut egui::Ui, checked: &mut bool, label: &str) -> egui::Response {
    checkbox_enabled(ui, checked, label, true)
}

pub fn checkbox_enabled(
    ui: &mut egui::Ui,
    checked: &mut bool,
    label: &str,
    enabled: bool,
) -> egui::Response {
    ui.horizontal(|ui| {
        let (rect, resp) = ui.allocate_exact_size(
            egui::vec2(14.0, 14.0),
            egui::Sense::click(),
        );
        let mut resp = resp.on_hover_cursor(if enabled {
            egui::CursorIcon::PointingHand
        } else {
            egui::CursorIcon::Default
        });
        let hovered = enabled && resp.hovered();
        let bg = if *checked {
            if enabled { theme::accent() } else { theme::CONTROL_BORDER }
        } else if !enabled {
            theme::BG
        } else if hovered {
            theme::HOVER
        } else {
            theme::SURFACE
        };
        let border = if *checked || hovered {
            if enabled { theme::accent() } else { theme::CONTROL_BORDER }
        } else {
            theme::CONTROL_BORDER
        };
        let painter = ui.painter();
        painter.rect_filled(rect, egui::CornerRadius::same(3), bg);
        painter.rect_stroke(
            rect,
            egui::CornerRadius::same(3),
            egui::Stroke::new(1.0, border),
            egui::StrokeKind::Inside,
        );
        if *checked {
            let c = rect.center();
            painter.line_segment(
                [egui::pos2(c.x - 3.5, c.y), egui::pos2(c.x - 1.0, c.y + 2.5)],
                egui::Stroke::new(1.6, egui::Color32::WHITE),
            );
            painter.line_segment(
                [egui::pos2(c.x - 1.0, c.y + 2.5), egui::pos2(c.x + 4.0, c.y - 3.5)],
                egui::Stroke::new(1.6, egui::Color32::WHITE),
            );
        }
        let mut clicked_label = false;
        if !label.is_empty() {
            let text = ui.add(
                egui::Label::new(
                    egui::RichText::new(label)
                        .size(13.0)
                        .color(if enabled { theme::TEXT } else { theme::MUTED }),
                )
                .sense(egui::Sense::click()),
            );
            clicked_label = enabled && text.clicked();
            resp = resp.union(text);
        }
        if enabled && (resp.clicked() || clicked_label) {
            *checked = !*checked;
            resp.mark_changed();
        }
        resp
    })
    .inner
}

pub fn slider(
    ui: &mut egui::Ui,
    value: &mut f32,
    min: f32,
    max: f32,
    width: f32,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(width, 20.0),
        egui::Sense::click_and_drag(),
    );
    let mut resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    let t = ((*value - min) / (max - min)).clamp(0.0, 1.0);
    let mid = rect.center().y;
    let track = egui::Rect::from_min_max(
        egui::pos2(rect.left(), mid - 2.0),
        egui::pos2(rect.right(), mid + 2.0),
    );
    let painter = ui.painter();
    painter.rect_filled(track, egui::CornerRadius::same(2), theme::CONTROL_BG);
    let filled_right = track.left() + track.width() * t;
    painter.rect_filled(
        egui::Rect::from_min_max(
            track.min,
            egui::pos2(filled_right, track.max.y),
        ),
        egui::CornerRadius::same(2),
        if ui.is_enabled() {
            theme::accent()
        } else {
            theme::CONTROL_BORDER
        },
    );
    painter.circle_filled(
        egui::pos2(filled_right, mid),
        7.0,
        if ui.is_enabled() {
            theme::SURFACE
        } else {
            theme::BG
        },
    );
    painter.circle_stroke(
        egui::pos2(filled_right, mid),
        7.0,
        egui::Stroke::new(
            1.0,
            if ui.is_enabled() {
                theme::CONTROL_BORDER_HOVER
            } else {
                theme::CONTROL_BORDER
            },
        ),
    );
    if ui.is_enabled() && (resp.dragged() || resp.clicked()) {
        if let Some(pos) = resp.interact_pointer_pos() {
            let f = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
            *value = min + f * (max - min);
            resp.mark_changed();
        }
    }
    resp
}

pub fn primary_button(ui: &mut egui::Ui, text: impl AsRef<str>) -> egui::Response {
    primary_button_enabled(ui, text, true)
}

pub fn primary_button_enabled(
    ui: &mut egui::Ui,
    text: impl AsRef<str>,
    enabled: bool,
) -> egui::Response {
    primary_button_sized(ui, text, 0.0, 28.0, enabled)
}

pub fn primary_button_sized(
    ui: &mut egui::Ui,
    text: impl AsRef<str>,
    width: f32,
    height: f32,
    enabled: bool,
) -> egui::Response {
    ui.scope(|ui| {
        let widgets = &mut ui.visuals_mut().widgets;
        widgets.inactive.bg_fill = theme::accent();
        widgets.inactive.weak_bg_fill = theme::accent();
        widgets.inactive.fg_stroke = egui::Stroke::new(1.0, egui::Color32::WHITE);
        widgets.hovered.bg_fill = theme::accent_dark1();
        widgets.hovered.weak_bg_fill = theme::accent_dark1();
        widgets.hovered.fg_stroke = egui::Stroke::new(1.0, egui::Color32::WHITE);
        widgets.hovered.bg_stroke = egui::Stroke::NONE;
        widgets.active.bg_fill = theme::accent_dark2();
        widgets.active.weak_bg_fill = theme::accent_dark2();
        widgets.active.fg_stroke = egui::Stroke::new(1.0, egui::Color32::WHITE);
        widgets.active.bg_stroke = egui::Stroke::NONE;
        widgets.noninteractive.bg_fill = theme::CONTROL_BORDER;
        widgets.noninteractive.weak_bg_fill = theme::CONTROL_BORDER;
        widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, theme::MUTED);

        ui.add_enabled(
            enabled,
            egui::Button::new(egui::RichText::new(text.as_ref()).size(13.0))
                .stroke(egui::Stroke::NONE)
                .corner_radius(theme::RADIUS)
                .min_size(egui::vec2(width, height)),
        )
    })
    .inner
}

pub fn secondary_button(ui: &mut egui::Ui, text: impl AsRef<str>) -> egui::Response {
    secondary_button_enabled(ui, text, true)
}

pub fn secondary_button_enabled(
    ui: &mut egui::Ui,
    text: impl AsRef<str>,
    enabled: bool,
) -> egui::Response {
    secondary_button_sized(ui, text, 0.0, 28.0, enabled)
}

pub fn secondary_button_sized(
    ui: &mut egui::Ui,
    text: impl AsRef<str>,
    width: f32,
    height: f32,
    enabled: bool,
) -> egui::Response {
    ui.scope(|ui| {
        for_each_widget_state(ui, |w| {
            w.bg_fill = theme::SECONDARY_BG;
            w.weak_bg_fill = theme::SECONDARY_BG;
            w.bg_stroke = egui::Stroke::NONE;
            w.fg_stroke = egui::Stroke::new(1.0, theme::TEXT);
        });
        ui.visuals_mut().widgets.hovered.bg_fill = theme::SECONDARY_HOVER;
        ui.visuals_mut().widgets.hovered.weak_bg_fill = theme::SECONDARY_HOVER;
        ui.visuals_mut().widgets.active.bg_fill = theme::SECONDARY_PRESSED;
        ui.visuals_mut().widgets.active.weak_bg_fill = theme::SECONDARY_PRESSED;
        ui.visuals_mut().widgets.noninteractive.bg_fill = theme::BG;
        ui.visuals_mut().widgets.noninteractive.weak_bg_fill = theme::BG;
        ui.visuals_mut().widgets.noninteractive.fg_stroke =
            egui::Stroke::new(1.0, theme::MUTED);
        ui.add_enabled(
            enabled,
            egui::Button::new(egui::RichText::new(text.as_ref()).size(13.0))
                .corner_radius(theme::RADIUS)
                .min_size(egui::vec2(width, height)),
        )
    })
    .inner
}

pub fn tertiary_button(ui: &mut egui::Ui, text: impl AsRef<str>) -> egui::Response {
    ui.scope(|ui| {
        for_each_widget_state(ui, |w| {
            w.bg_fill = egui::Color32::TRANSPARENT;
            w.weak_bg_fill = egui::Color32::TRANSPARENT;
            w.bg_stroke = egui::Stroke::NONE;
            w.fg_stroke = egui::Stroke::new(1.0, theme::TEXT);
        });
        ui.visuals_mut().widgets.hovered.bg_fill = theme::HOVER;
        ui.visuals_mut().widgets.active.bg_fill = theme::SELECTED;
        ui.visuals_mut().widgets.noninteractive.fg_stroke =
            egui::Stroke::new(1.0, theme::MUTED);
        ui.add(
            egui::Button::new(egui::RichText::new(text.as_ref()).size(13.0))
                .corner_radius(theme::RADIUS)
                .min_size(egui::vec2(0.0, 28.0)),
        )
    })
    .inner
}

pub fn destructive_button(ui: &mut egui::Ui, text: impl AsRef<str>) -> egui::Response {
    ui.scope(|ui| {
        for_each_widget_state(ui, |w| {
            w.bg_fill = egui::Color32::TRANSPARENT;
            w.weak_bg_fill = egui::Color32::TRANSPARENT;
            w.bg_stroke = egui::Stroke::NONE;
            w.fg_stroke = egui::Stroke::new(1.0, theme::DANGER);
        });
        ui.visuals_mut().widgets.hovered.bg_fill = theme::DANGER_SOFT;
        ui.visuals_mut().widgets.active.bg_fill = theme::DANGER_SOFT;
        ui.visuals_mut().widgets.noninteractive.fg_stroke =
            egui::Stroke::new(1.0, theme::MUTED);
        ui.add(
            egui::Button::new(egui::RichText::new(text.as_ref()).size(13.0))
                .corner_radius(theme::RADIUS)
                .min_size(egui::vec2(0.0, 28.0)),
        )
    })
    .inner
}

fn for_each_widget_state(
    ui: &mut egui::Ui,
    f: impl Fn(&mut egui::style::WidgetVisuals),
) {
    let widgets = &mut ui.visuals_mut().widgets;
    for w in [
        &mut widgets.noninteractive,
        &mut widgets.inactive,
        &mut widgets.hovered,
        &mut widgets.active,
        &mut widgets.open,
    ] {
        f(w);
    }
}
