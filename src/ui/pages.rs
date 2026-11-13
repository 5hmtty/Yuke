use super::*;
use super::{theme, widgets};
use crate::i18n_keys::k;
use crate::lang::t;
use crate::live;
use eframe::egui;

/// Shared content column for every page: the table and forms grow with the
/// window up to this width, then stay centred instead of stretching edge to edge.
const CONTENT_W: f32 = 960.0;

/// Content column: constrain the content to `max_w` and **centre the whole column**.
fn content_column<R>(ui: &mut egui::Ui, max_w: f32, body: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let avail = ui.available_width();
    let inner = if max_w > 0.0 { avail.min(max_w) } else { avail };
    let pad = ((avail - inner) / 2.0).max(0.0);
    let mut out = None;
    let rect = egui::Rect::from_min_size(
        ui.cursor().min + egui::vec2(pad, 0.0),
        egui::vec2(inner, ui.available_height()),
    );
    ui.scope_builder(
        egui::UiBuilder::new()
            .max_rect(rect)
            .layout(egui::Layout::top_down(egui::Align::Min)),
        |ui| {
            out = Some(body(ui));
        },
    );
    out.expect("the content_column closure is always called exactly once")
}

pub(super) fn count_badge(ui: &mut egui::Ui, n: usize) {
    let bg = theme::HOVER;
    let fg = theme::MUTED;
    egui::Frame::NONE
        .fill(bg)
        .corner_radius(6.0)
        .inner_margin(egui::Margin::symmetric(6, 1))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(n.to_string()).small().color(fg));
        });
}

fn lang_label(id: &str) -> String {
    match id {
        "zh" => "中文".to_string(),
        "en" => "English".to_string(),
        other => other.to_string(),
    }
}

fn settings_section_header(ui: &mut egui::Ui, text: &str) {
    ui.label(egui::RichText::new(text).size(14.0).color(theme::MUTED));
    ui.add_space(4.0);
}

fn settings_section_divider(ui: &mut egui::Ui) {
    ui.add_space(6.0);
    ui.separator();
    ui.add_space(8.0);
}

fn settings_grid(id: &str, ui: &mut egui::Ui, body: impl FnOnce(&mut egui::Ui)) {
    egui::Grid::new(id)
        .num_columns(2)
        .min_col_width(140.0)
        .max_col_width(150.0)
        .spacing([12.0, 8.0])
        .show(ui, body);
}

pub(super) struct CmdRow {
    pub name: String,
    pub display: String,
    pub key: String,
    pub enabled: bool,
    pub recs: usize,
    pub mode: String,
    /// "Multi-pronunciation" display value: explicit checkbox > template-derived (exp_nuclei >= 2)
    pub multi: bool,
}

/// Sort key for the pronunciation list (only one variant matches at a time, so cross-variant comparison never happens -- enum order is irrelevant).
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum CmdKey {
    Name(String),
    Mode(String),
    Key(String),
    Recs(usize),
}

/// Name and mapped key are compared via `to_lowercase` (otherwise `B` would sort before `a`); the recording count is **numeric**
/// (not lexicographic: `10` must sort after `9`); ties fall back to id.
pub(super) fn sort_cmd_rows(rows: &mut Vec<CmdRow>, col: CmdCol, desc: bool) {
    let key_of = |r: &CmdRow| match col {
        CmdCol::Name => CmdKey::Name(r.display.to_lowercase()),
        CmdCol::Mode => CmdKey::Mode(r.mode.clone()),
        CmdCol::Key => CmdKey::Key(r.key.to_lowercase()),
        CmdCol::Recs => CmdKey::Recs(r.recs),
    };
    sort_table_rows(rows, desc, key_of, |r| r.name.clone());
}

impl ViqApp {
    pub(super) fn draw_sidebar(&mut self, ctx: &egui::Context) {
        let collapsed = self.sidebar_collapsed;
        let width = if collapsed { 60.0 } else { theme::SIDEBAR_W };
        egui::SidePanel::left("nav_sidebar")
            .exact_width(width)
            .resizable(false)
            .frame(theme::sidebar_frame())
            .show(ctx, |ui| {
                ui.add_space(2.0);
                if collapsed {
                    ui.vertical_centered(|ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(t(k::UI_APP_NAME))
                                    .size(14.0)
                                    .strong()
                                    .color(theme::TEXT),
                            )
                            .truncate(),
                        );
                        ui.add_space(8.0);
                        if widgets::collapse_button(ui, true).clicked() {
                            self.sidebar_collapsed = false;
                        }
                    });
                    ui.add_space(16.0);
                } else {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(t(k::UI_APP_NAME))
                                .size(17.0)
                                .strong()
                                .color(theme::TEXT),
                        );
                        ui.with_layout(
                            egui::Layout::right_to_left(egui::Align::Center),
                            |ui| {
                                if widgets::collapse_button(ui, false).clicked() {
                                    self.sidebar_collapsed = true;
                                }
                            },
                        );
                    });
                    ui.label(egui::RichText::new("Yuke").size(11.0).color(theme::MUTED));
                    ui.add_space(18.0);
                }

                let items = [
                    (Tab::Home, t(k::UI_TAB_HOME), widgets::NavIcon::Home),
                    (Tab::Pron, t(k::UI_TAB_CMDS), widgets::NavIcon::Mapping),
                    (
                        Tab::Settings,
                        t(k::UI_TAB_SETTINGS),
                        widgets::NavIcon::Settings,
                    ),
                ];
                for (tab, label, icon) in items {
                    if widgets::nav_item(ui, self.tab == tab, &label, icon, collapsed).clicked() {
                        // Clicking the Commands tab while editing leaves the editor (macro page first).
                        if tab == Tab::Pron {
                            if self.macro_editor_open.is_some() {
                                self.macro_editor_open = None;
                                self.macro_edit_for = None;
                            }
                            if self.pron_open.is_some() {
                                self.leave_edit_page();
                            }
                        }
                        self.tab = tab;
                        if tab == Tab::Pron {
                            self.refresh_rec_counts();
                        }
                    }
                    ui.add_space(2.0);
                }

                // About sits at the bottom of the navigation column.
                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    if widgets::nav_item(
                        ui,
                        self.tab == Tab::About,
                        &t(k::UI_TTL_ABOUT),
                        widgets::NavIcon::Info,
                        collapsed,
                    )
                    .clicked()
                    {
                        self.tab = Tab::About;
                    }
                });
            });
    }

    /// Persistent problems belong in the status bar, not in the page body (inline
    /// banners push the layout around and break the visual rhythm).
    fn current_alert(&self) -> Option<(String, egui::Color32)> {
        use std::sync::atomic::Ordering;
        if crate::ui::FONT_MISSING.load(Ordering::Relaxed) {
            return Some((t(k::MSG_WARN_FONT_MISSING), theme::DANGER));
        }
        if let Some(c) = &self.ctx {
            let silent = c
                .proc
                .lock()
                .ok()
                .and_then(|p| p.frames_since_audible())
                .unwrap_or(0);
            if silent > 600 {
                return Some((t(k::MSG_WARN_NO_MIC), theme::DANGER));
            }
        }
        let enabled_n = self
            .cfg
            .get("commands")
            .and_then(|v| v.as_object())
            .map(|o| {
                o.values()
                    .filter(|c| c.get("enabled").and_then(|x| x.as_bool()).unwrap_or(false))
                    .count()
            })
            .unwrap_or(0);
        if enabled_n == 0 {
            return Some((t(k::UI_HINT_NO_ENABLED_CMDS), theme::WARNING));
        }
        if self.tab == Tab::Pron {
            if let Some(cmd) = &self.pron_open {
                if self.rec_counts.get(cmd).copied().unwrap_or(0) == 0 {
                    return Some((t(k::UI_HINT_NO_RECS), theme::WARNING));
                }
            }
        }
        if let Some(name) = &self.active_group {
            if self.group_dirty() == Some(true) {
                return Some((
                    crate::tfmt!(k::UI_LBL_ACTIVE_GROUP_UNSAVED, name),
                    theme::WARNING,
                ));
            }
        }
        None
    }

    pub(super) fn draw_status_bar(&mut self, ui: &mut egui::Ui) {
        let rect = ui.max_rect();
        // Soft shadow under the top edge so the status bar reads as a separate
        // surface instead of one more white strip.
        let shade = egui::Color32::from_black_alpha(10);
        let clear = egui::Color32::TRANSPARENT;
        let top = rect.top();
        let bottom = (top + 6.0).min(rect.bottom());
        let mut mesh = egui::Mesh::default();
        mesh.colored_vertex(egui::pos2(rect.left(), top), shade);
        mesh.colored_vertex(egui::pos2(rect.right(), top), shade);
        mesh.colored_vertex(egui::pos2(rect.left(), bottom), clear);
        mesh.colored_vertex(egui::pos2(rect.right(), bottom), clear);
        mesh.add_triangle(0, 1, 2);
        mesh.add_triangle(2, 1, 3);
        ui.painter().add(egui::Shape::mesh(mesh));
        ui.painter().hline(
            rect.x_range(),
            rect.top(),
            egui::Stroke::new(1.0, theme::BORDER),
        );
        ui.horizontal_centered(|ui| {
            ui.label(
                egui::RichText::new(format!("v{}", env!("CARGO_PKG_VERSION")))
                    .size(11.0)
                    .color(theme::MUTED),
            );
            ui.add_space(10.0);
            let alert = self.current_alert();
            self.status_alert = alert.as_ref().map(|(m, _)| m.clone());
            let (full, color) = match &alert {
                Some((message, color)) => (message.clone(), *color),
                None => (self.status.clone(), theme::MUTED),
            };
            let long = full.chars().count() > 42;
            let text = if alert.is_some() {
                full.clone()
            } else if full.is_empty() {
                t(k::UI_HINT_APP_TAGLINE)
            } else if long {
                t(k::UI_LBL_STATUS_ATTENTION)
            } else {
                full.clone()
            };
            let reserve = 120.0 + if long { 52.0 } else { 0.0 };
            let text_w = (ui.available_width() - reserve).max(80.0);
            ui.add_sized(
                egui::vec2(text_w, 16.0),
                egui::Label::new(egui::RichText::new(&text).size(12.0).color(color)).truncate(),
            )
            .on_hover_text(&full);
            if long && widgets::text_link(ui, &t(k::UI_BTN_DETAILS)).clicked() {
                self.status_detail_open = true;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let running = self.ctx.is_some();
                let loading = self.capture_job != CaptureJob::None || self.warming;
                let paused =
                    running && !self.enabled_flag.load(std::sync::atomic::Ordering::Relaxed);
                let (color, label) = if loading {
                    (theme::accent(), t(k::UI_LBL_STATE_LOADING))
                } else if paused {
                    (theme::WARNING, t(k::UI_LBL_STATE_PAUSED))
                } else if running {
                    (theme::SUCCESS, t(k::UI_LBL_STATE_RECOGNIZING))
                } else {
                    (theme::MUTED, t(k::UI_LBL_STATE_NOT_RUNNING))
                };
                ui.label(egui::RichText::new(label).size(12.0).color(theme::MUTED));
                widgets::status_dot(ui, color);
            });
        });
    }

    /// Tab 1, Home: master switch + start input + save recordings + voice toggle + key toggle
    /// + level meter (always visible) + trigger log
    pub(super) fn tab_home(&mut self, ui: &mut egui::Ui) {
        content_column(ui, CONTENT_W, |ui| {
            widgets::page_header_home(
                ui,
                t(k::UI_TAB_HOME),
                t(k::UI_HINT_APP_TAGLINE),
                |_ui| {},
            );

            let running = self.ctx.is_some();
            let loading = self.capture_job != CaptureJob::None || self.warming;
            let paused = !self.enabled_flag.load(std::sync::atomic::Ordering::Relaxed);
            let mut snap = None;
            if let Some(c) = &self.ctx {
                snap = c.proc.lock().ok().map(|p| {
                    (
                        p.last_volume(),
                        p.is_speaking(),
                        p.keypress_count(),
                        p.rejected_nuclei(),
                    )
                });
            }
            let (vol, _speaking, count, rejected) = snap.unwrap_or((0.0, false, 0, 0));
            let enabled_n = self
                .cfg
                .get("commands")
                .and_then(|v| v.as_object())
                .map(|o| {
                    o.values()
                        .filter(|c| c.get("enabled").and_then(|x| x.as_bool()).unwrap_or(false))
                        .count()
                })
                .unwrap_or(0);
            let summary = crate::lang::tf(
                k::UI_LBL_SUMMARY,
                &[
                    ("{n}", &count.to_string()),
                    ("{k}", &enabled_n.to_string()),
                    ("{r}", &rejected.to_string()),
                ],
            );

            let (state_color, state_label) = if loading {
                (theme::MUTED, t(k::UI_LBL_STATE_LOADING))
            } else if !running {
                (theme::MUTED, t(k::UI_LBL_STATE_NOT_RUNNING))
            } else if paused {
                (theme::WARNING, t(k::UI_LBL_STATE_PAUSED))
            } else {
                (theme::SUCCESS, t(k::UI_LBL_STATE_RECOGNIZING))
            };
            ui.horizontal(|ui| {
                let btn_w = 168.0;
                let left_w = (ui.available_width() - btn_w - 12.0).max(140.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(left_w, 40.0),
                    egui::Layout::bottom_up(egui::Align::LEFT),
                    |ui| {
                        ui.label(
                            egui::RichText::new(&summary)
                                .size(12.0)
                                .color(theme::MUTED),
                        );
                        ui.horizontal(|ui| {
                            widgets::status_dot(ui, state_color);
                            ui.label(
                                egui::RichText::new(state_label)
                                    .size(16.0)
                                    .strong()
                                    .color(theme::TEXT),
                            );
                        });
                    },
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::BOTTOM), |ui| {
                    let btn = if running {
                        t(k::UI_BTN_STOP_RECOGNITION)
                    } else {
                        t(k::UI_BTN_START_RECOGNITION)
                    };
                    if widgets::primary_button_sized(ui, &btn, btn_w, 36.0, !loading).clicked() {
                        self.toggle_capture();
                    }
                });
            });

            ui.add_space(10.0);

            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(t(k::UI_LBL_LIVE_LEVEL))
                        .size(12.0)
                        .color(theme::MUTED),
                );
                let frac = (vol / 0.02).clamp(0.0, 1.0);
                let bar_w = (ui.available_width() - 70.0).max(80.0);
                let (rect, _) = ui.allocate_exact_size(
                    egui::vec2(bar_w, 6.0),
                    egui::Sense::hover(),
                );
                let painter = ui.painter();
                painter.rect_filled(rect, egui::CornerRadius::same(3), theme::BORDER);
                if frac > 0.0 {
                    painter.rect_filled(
                        egui::Rect::from_min_size(
                            rect.min,
                            egui::vec2(rect.width() * frac, rect.height()),
                        ),
                        egui::CornerRadius::same(3),
                        theme::TEXT,
                    );
                }
                // Directly after the meter (not pushed to the far right): the live value
                // while audible, the muted label when silent.
                let text = if vol > 0.001 {
                    format!("{vol:.3}")
                } else {
                    t(k::UI_LBL_MUTED)
                };
                ui.label(egui::RichText::new(text).size(12.0).color(theme::MUTED));
            });

            ui.add_space(10.0);

            ui.horizontal(|ui| {
                let mut enabled =
                    self.enabled_flag.load(std::sync::atomic::Ordering::Relaxed);
                if widgets::switch_inline(ui, &mut enabled, &t(k::UI_BTN_ENABLE_INPUT)).changed() {
                    self.enabled_flag
                        .store(enabled, std::sync::atomic::Ordering::Relaxed);
                    if let Some(c) = &self.ctx {
                        c.proc
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .set_enabled(enabled);
                    }
                    self.last_enabled_seen = enabled;
                    self.status = if enabled {
                        t(k::MSG_KEYS_RESUMED)
                    } else {
                        t(k::MSG_KEYS_PAUSED)
                    };
                    self.log(&self.status.clone());
                }
                ui.add_space(24.0);
                let mut rec = self.settings.record_enabled;
                if widgets::switch_inline(ui, &mut rec, &t(k::UI_BTN_SAVE_RECORDINGS)).changed() {
                    self.settings.record_enabled = rec;
                    self.persist_settings();
                    if let Some(c) = &self.ctx {
                        c.rec.set_record_enabled(rec);
                    }
                }
            });

            ui.add_space(8.0);
            ui.separator();
            ui.add_space(6.0);

            ui.label(
                egui::RichText::new(t(k::UI_LBL_TRIGGER_LOG))
                    .size(14.0)
                    .strong()
                    .color(theme::TEXT),
            );
            ui.add_space(6.0);
            let view_h = (ui.available_height() - 72.0).max(160.0);
            egui::ScrollArea::vertical()
                .id_salt("home_log_scroll")
                .auto_shrink([false, false])
                .max_height(view_h)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    if self.log_lines.is_empty() {
                        ui.label(
                            egui::RichText::new(t(k::UI_HINT_EMPTY_LOG))
                                .size(12.0)
                                .color(theme::MUTED),
                        );
                    }
                    for row in &self.log_lines {
                        crate::ui::logs::draw_log_row(ui, row);
                    }
                });

            ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                ui.label(
                    egui::RichText::new(t(k::UI_HINT_DISCLAIMER_KEYS))
                        .size(11.0)
                        .color(theme::MUTED),
                );
            });
        });
    }

    /// Tab 2, Commands: group area (pinned on top, see pron_list_ui) + pronunciation list (checkbox / name / key / recording count);
    /// "Edit" opens a floating dialog (pron_open only toggles the dialog, it no longer swaps page content)
    pub(super) fn tab_pron(&mut self, ui: &mut egui::Ui) {
        content_column(ui, CONTENT_W, |ui| {
            if self.macro_editor_open.is_some() {
                self.macro_edit_page(ui);
            } else if self.pron_open.is_some() {
                self.pron_edit_page(ui);
            } else {
                self.pron_list_ui(ui);
            }
        });
    }

    pub(super) fn tab_about(&mut self, ui: &mut egui::Ui) {
        content_column(ui, CONTENT_W, |ui| {
            widgets::page_header(
                ui,
                t(k::UI_TTL_ABOUT),
                t(k::UI_HINT_APP_TAGLINE),
                |_ui| {},
            );
            let ver = env!("CARGO_PKG_VERSION");
            ui.label(
                egui::RichText::new(crate::tfmt!(k::UI_APP_NAME_VER, ver))
                    .size(16.0)
                    .strong()
                    .color(theme::TEXT),
            );
            ui.add_space(10.0);
            ui.separator();
            ui.add_space(10.0);

            ui.horizontal(|ui| {
                ui.label(t(k::UI_LBL_PRIVACY_EMAIL));
                ui.hyperlink_to(t(k::UI_BTN_PRIVACY_POLICY), crate::update::PRIVACY_URL);
                ui.label("·");
                ui.hyperlink_to("shmtty@qq.com", "mailto:shmtty@qq.com");
            });
            ui.horizontal(|ui| {
                ui.label(t(k::UI_LBL_SUPPORT_DEV));
                ui.hyperlink_to("afdian.com/a/shmtty", "https://afdian.com/a/shmtty");
            });
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(t(k::UI_HINT_PRIVACY_LOCAL))
                    .size(12.0)
                    .color(theme::MUTED),
            );
            ui.add_space(10.0);
            ui.separator();
            ui.add_space(10.0);

            if let Some(new_ver) = &self.latest_update {
                ui.horizontal(|ui| {
                    ui.label(crate::tfmt!(k::MSG_UPDATE_AVAILABLE_SHORT, new_ver));
                    ui.hyperlink_to(t(k::UI_BTN_DOWNLOAD_PAGE), crate::update::DOWNLOAD_URL);
                });
                ui.add_space(8.0);
            }
            ui.horizontal(|ui| {
                if widgets::secondary_button_enabled(
                    ui,
                    t(k::UI_BTN_CHECK_UPDATE),
                    !self.update_check_inflight,
                )
                .clicked()
                {
                    self.update_check_inflight = true;
                    spawn_update_check(&self.update_check_tx, ui.ctx());
                }
                if self.update_check_inflight {
                    ui.spinner();
                }
            });
        });
    }

    fn pron_list_ui(&mut self, ui: &mut egui::Ui) {
        enum Action {
            Toggle(String, bool),
            Edit(String),
            SetKey(String, String),
            OpenMacroEditor(String), // The table's macro action opens the macro editor directly
            DeleteCommand(String),
            ApplyGroup(String),
            OverwriteGroup(String),
            DeleteGroup(String),
            RenameGroup,
            GenProtoFull,
            AddCommand,
            ToggleAll(bool), // Header select-all: one log entry per save (unlike the per-row toggle)
            ToggleMulti(String, bool), // Multi-pronunciation checkbox: persists multi_nuclei
        }
        let mut actions: Vec<Action> = Vec::new();
        widgets::page_header(
            ui,
            t(k::UI_TAB_CMDS),
            t(k::UI_HINT_CMDS_SUBTITLE),
            |_ui| {},
        );

        // -- Group area (pinned; simplified interaction: a checkbox applies and saves immediately, a dropdown applies on selection) --
        // Active group status line; an unsaved-group warning is raised in the status bar instead.
        match &self.active_group {
            Some(name) => {
                ui.colored_label(
                    theme::SUCCESS,
                    crate::tfmt!(k::UI_LBL_ACTIVE_GROUP, name),
                );
            }
            None => {
                ui.weak(t(k::UI_LBL_ACTIVE_GROUP_NONE));
            }
        }
        // Group row: the dropdown **applies on selection** (switches every pronunciation's enabled state to that group); overwrite-save,
        // rename and delete (double-click confirmation) keep their semantics
        ui.horizontal(|ui| {
            ui.label(t(k::UI_LBL_GROUP));
            let names: Vec<String> = self.groups.keys().cloned().collect();
            let prev_sel = self.group_sel.clone();
            let sel_text = if self.group_sel.is_empty() {
                t(k::UI_OPT_NO_GROUP)
            } else {
                self.group_sel.clone()
            };
            egui::ComboBox::from_id_salt("group_select")
                .selected_text(sel_text)
                .width(160.0 - 2.0 * ui.spacing().button_padding.x) // ComboBox::width is the minimum of (total width - 2x padding); compensate to an actual width of 160
                .show_ui(ui, |ui| {
                    for n in &names {
                        ui.selectable_value(&mut self.group_sel, n.clone(), n);
                    }
                });
            if self.group_sel != prev_sel && !self.group_sel.is_empty() {
                let dirty = matches!(self.group_dirty(), Some(true))
                    && Some(self.group_sel.clone()) == self.active_group;
                let armed = self.group_switch_armed.as_deref() == Some(self.group_sel.as_str());
                if dirty && !armed {
                    // First click: arms the confirmation for that target (status bar hint), no action yet
                    self.group_switch_armed = Some(self.group_sel.clone());
                    self.status = t(k::MSG_CONFIRM_SWITCH_GROUP);
                } else {
                    self.group_switch_armed = None;
                    actions.push(Action::ApplyGroup(self.group_sel.clone()));
                }
            } else if self.group_sel != prev_sel {
                self.group_switch_armed = None;
            }
            if widgets::secondary_button(ui, t(k::UI_BTN_OVERWRITE_SAVE)).clicked() && !self.group_sel.is_empty() {
                actions.push(Action::OverwriteGroup(self.group_sel.clone()));
            }
            if widgets::secondary_button(ui, t(k::UI_BTN_RENAME)).clicked() && !self.group_sel.is_empty() {
                actions.push(Action::RenameGroup);
            }
            // Double-click delete -- the first click turns the button red ("confirm delete"), the second executes (valid for 5 s)
            let armed_group = !self.group_sel.is_empty()
                && self.armed_is(&ArmedDelete::Group(self.group_sel.clone()));
            let label = if armed_group {
                t(k::UI_BTN_CONFIRM_DELETE)
            } else {
                t(k::UI_BTN_DELETE_GROUP)
            };
            let del_btn = widgets::destructive_button(ui, &label);
            if del_btn.clicked() && !self.group_sel.is_empty() {
                actions.push(Action::DeleteGroup(self.group_sel.clone()));
            }
            if widgets::secondary_button(ui, t(k::UI_BTN_NEW_GROUP)).clicked() {
                self.group_new_open = true;
                self.new_group_name.clear();
            }
        });
        ui.add_space(8.0);
        ui.separator();
        ui.add_space(8.0);

        // -- Toolbar ("+ New pronunciation" is the first button in the list) --
        ui.horizontal(|ui| {
            // -- New-pronunciation entry (dialog: name + optional key -> opens the edit dialog afterwards for recording) --
            if widgets::primary_button(ui, t(k::UI_BTN_NEW_CMD)).clicked() {
                actions.push(Action::AddCommand);
            }
            let busy = self.proto_busy() || self.capture_job != CaptureJob::None || self.warming;
            let n_cmds = self.rec_counts.len();
            let n_recs: usize = self.rec_counts.values().sum();
            let resp = widgets::secondary_button_enabled(ui, t(k::UI_BTN_REBUILD_ALL), !busy);
            if resp.clicked() {
                if n_cmds > 0 {
                    self.confirm = Some(Confirm::RegenAll {
                        cmds: n_cmds,
                        recs: n_recs,
                    });
                } else {
                    actions.push(Action::GenProtoFull);
                }
            }
        });
        ui.add_space(6.0);

        let mut rows: Vec<CmdRow> = Vec::new();
        if let Some(cmds) = self.cfg.get("commands").and_then(|v| v.as_object()) {
            for (name, c) in cmds {
                let display = c
                    .get("phrase")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(name);
                let key = c
                    .get("key")
                    .and_then(|v| v.as_str())
                    .unwrap_or("-")
                    .to_string();
                rows.push(CmdRow {
                    name: name.clone(),
                    display: display.to_string(),
                    key,
                    enabled: c.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true),
                    recs: *self.rec_counts.get(name).unwrap_or(&0),
                    mode: c
                        .get("mode")
                        .and_then(|v| v.as_str())
                        .unwrap_or("tap")
                        .to_string(),
                    multi: c
                        .get("multi_nuclei")
                        .and_then(|v| v.as_bool())
                        .unwrap_or_else(|| self.cmd_multi_auto.get(name).copied().unwrap_or(false)),
                });
            }
        }
        match self.cmd_sort {
            Some((col, desc)) => sort_cmd_rows(&mut rows, col, desc),
            None => rows.sort_by(|a, b| a.name.cmp(&b.name)),
        }
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(t(k::UI_LBL_COMMAND_LIST)).size(14.0).strong());
            count_badge(ui, rows.len());
        });
        let view_h = (ui.available_height() - 8.0).max(160.0);
        if rows.is_empty() {
            ui.weak(t(k::UI_HINT_EMPTY_CMDS));
        }
        if !rows.is_empty() {
        let list_h = (view_h - 32.0).max(120.0);
        let rh = 34.0;
        ui.scope(|ui| {
            ui.set_max_width(ui.available_width());
            // With resizable on, egui_extras draws full-height column separators using `noninteractive.bg_stroke`;
            // clearing it shows them only on hover or drag (same treatment as the edit-pronunciation table).
            ui.style_mut().visuals.widgets.noninteractive.bg_stroke = egui::Stroke::NONE;
            egui_extras::TableBuilder::new(ui)
                .id_salt("pron_table")
                .striped(true)
                .resizable(true)
                .min_scrolled_height((list_h - 30.0).max(80.0))
                .max_scroll_height(list_h)
                .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                // Enabled / name (flex) / mode / key / recs / multi / actions. The name column
                // absorbs the spare width; the fixed columns shrink down to their minimums
                // before the table starts clipping.
                .column(egui_extras::Column::initial(40.0).at_least(36.0))
                .column(
                    egui_extras::Column::remainder()
                        .at_least(70.0)
                        .clip(true),
                )
                .column(egui_extras::Column::initial(72.0).at_least(56.0))
                .column(
                    egui_extras::Column::initial(140.0)
                        .at_least(80.0)
                        .clip(true),
                )
                .column(egui_extras::Column::initial(52.0).at_least(40.0))
                .column(egui_extras::Column::initial(52.0).at_least(40.0))
                .column(egui_extras::Column::exact(112.0))
                .header(30.0, |mut header| {
                    // Header select-all checkbox: checked = select all, unchecked = select none (a mixed state renders unchecked; one click selects all)
                    let all_on = rows.iter().all(|r| r.enabled);
                    header.col(|ui| {
                        let mut header_all = all_on;
                        if widgets::checkbox(ui, &mut header_all, &t(k::UI_TBL_ENABLED)).changed() {
                            actions.push(Action::ToggleAll(header_all));
                        }
                    });
                    header.col(|ui| {
                        sort_header(ui, &t(k::UI_TBL_NAME), CmdCol::Name, &mut self.cmd_sort);
                    });
                    header.col(|ui| {
                        sort_header(
                            ui,
                            &t(k::UI_TBL_TRIGGER_MODE),
                            CmdCol::Mode,
                            &mut self.cmd_sort,
                        );
                    });
                    header.col(|ui| {
                        sort_header(
                            ui,
                            &t(k::UI_TBL_KEY_MAPPING),
                            CmdCol::Key,
                            &mut self.cmd_sort,
                        );
                    });
                    header.col(|ui| {
                        sort_header(
                            ui,
                            &t(k::UI_TBL_REC_COUNT),
                            CmdCol::Recs,
                            &mut self.cmd_sort,
                        );
                    });
                    header.col(|ui| {
                        ui.weak(t(k::UI_TBL_MULTI))
                            .on_hover_text(t(k::UI_HINT_MULTI));
                    });
                    header.col(|ui| {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.add_space(8.0);
                            ui.weak(t(k::UI_TBL_ACTIONS));
                        });
                    });
                })
                .body(|mut body| {
                    for r in &rows {
                        body.row(rh, |mut row| {
                            row.col(|ui| {
                                let mut on = r.enabled;
                                if widgets::checkbox(ui, &mut on, "").changed() && on != r.enabled {
                                    actions.push(Action::Toggle(r.name.clone(), on));
                                }
                            });
                            row.col(|ui| {
                                ui.add(egui::Label::new(&r.display).truncate());
                            });
                            row.col(|ui| {
                                let mode_text = mode_label(&r.mode);
                                if r.mode == "macro" {
                                    if widgets::secondary_button(ui, t(k::UI_BTN_MACRO_EDIT)).clicked() {
                                        actions.push(Action::OpenMacroEditor(r.name.clone()));
                                    }
                                } else {
                                    ui.weak(mode_text);
                                }
                            });
                            row.col(|ui| {
                                if r.mode == "macro" {
                                    ui.weak("—");
                                } else {
                                    let cfg_key = r.key.clone();
                                    let buf = self
                                        .key_edit_bufs
                                        .entry(r.name.clone())
                                        .or_insert_with(|| cfg_key.clone());
                                    let kresp = ui.add(
                                        egui::TextEdit::singleline(buf)
                                            .id_salt(format!("pron_key_{}", r.name))
                                            .background_color(theme::FIELD_BG)
                                    .margin(egui::Margin::symmetric(8, 6))
                                            .desired_width((ui.available_width() - 6.0).max(60.0)),
                                    );
                                    let committed = (kresp.lost_focus()
                                        || ui.input(|i| i.key_pressed(egui::Key::Enter)))
                                        && buf.trim() != r.key
                                        && !buf.trim().is_empty();
                                    if committed {
                                        let v = buf.trim().to_uppercase();
                                        *buf = v.clone();
                                        actions.push(Action::SetKey(r.name.clone(), v));
                                    }
                                }
                            });
                            row.col(|ui| {
                                if r.recs == 0 {
                                    // 0 recordings = not yet recognisable; the red highlight itself is the hint
                                    ui.colored_label(theme::DANGER, "0");
                                } else {
                                    ui.label(format!("{}", r.recs));
                                }
                            });
                            row.col(|ui| {
                                let mut m = r.multi;
                                if widgets::checkbox(ui, &mut m, "").changed() && m != r.multi {
                                    actions.push(Action::ToggleMulti(r.name.clone(), m));
                                }
                            });
                            row.col(|ui| {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.add_space(8.0);
                                        let armed_cmd = self
                                            .armed_is(&ArmedDelete::Command(r.name.clone()));
                                        let label = if armed_cmd {
                                            t(k::UI_BTN_CONFIRM_DELETE)
                                        } else {
                                            t(k::UI_BTN_DELETE)
                                        };
                                        if widgets::destructive_button(ui, &label).clicked() {
                                            actions.push(Action::DeleteCommand(r.name.clone()));
                                        }
                                        if widgets::secondary_button(ui, t(k::UI_BTN_EDIT))
                                            .clicked()
                                        {
                                            actions.push(Action::Edit(r.name.clone()));
                                        }
                                    },
                                );
                            });
                        });
                    }
                });
        });
        }

        // Perform the action (outside the closure, to avoid borrow conflicts)
        for a in actions {
            match a {
                Action::Toggle(name, on) => {
                    self.set_cmd_field(&name, "enabled", serde_json::Value::Bool(on));
                    self.persist_cfg();
                    self.log(&crate::tfmt!(
                        "pronunciation {name} enabled -> {on}",
                        name,
                        on
                    ));
                }
                Action::ToggleMulti(name, on) => {
                    self.set_cmd_field(&name, "multi_nuclei", serde_json::Value::Bool(on));
                    self.persist_cfg();
                    self.log(&crate::tfmt!(
                        "pronunciation {name} multi-pronunciation -> {on} (applies the next time recognition starts)",
                        name,
                        on
                    ));
                }
                Action::ToggleAll(on) => {
                    let names: Vec<String> = self
                        .cfg
                        .get("commands")
                        .and_then(|v| v.as_object())
                        .map(|o| o.keys().cloned().collect())
                        .unwrap_or_default();
                    let mut changed = 0usize;
                    for name in names {
                        let cur = self
                            .cfg
                            .get("commands")
                            .and_then(|c| c.get(&name))
                            .and_then(|c| c.get("enabled"))
                            .and_then(|v| v.as_bool())
                            .unwrap_or(true);
                        if cur != on {
                            self.set_cmd_field(&name, "enabled", serde_json::Value::Bool(on));
                            changed += 1;
                        }
                    }
                    if changed > 0 {
                        self.persist_cfg();
                        self.log(&crate::tfmt!(
                            "all pronunciations enabled -> {on} ({changed} changes)",
                            on,
                            changed
                        ));
                    }
                }
                Action::Edit(name) => {
                    if self.pron_open.is_some() && self.pron_open.as_deref() != Some(name.as_str())
                    {
                        self.close_edit_popup();
                    }
                    // Entering from the list always starts in edit mode (the first row shows the pronunciation name rather than a name field)
                    self.pron_new = false;
                    self.pron_new_focus = false;
                    self.add_phrase.clear();
                    self.key_edit = self
                        .cfg
                        .get("commands")
                        .and_then(|v| v.get(&name))
                        .and_then(|c| c.get("key"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    self.refresh_rec_list(&name);
                    self.refresh_proto_cover();
                    self.pron_open = Some(name);
                }
                Action::DeleteCommand(name) => {
                    // Double-click delete -- the first click arms it (button turns red), the second executes
                    let kind = ArmedDelete::Command(name.clone());
                    if self.armed_is(&kind) {
                        self.armed_delete = None;
                        self.delete_command(&name);
                    } else {
                        self.armed_delete = Some((kind, std::time::Instant::now()));
                    }
                }
                Action::SetKey(name, key) => {
                    self.set_cmd_field(&name, "key", serde_json::Value::String(key.clone()));
                    self.persist_cfg();
                    self.log(&crate::tfmt!(
                        "pronunciation {name} key -> {key}",
                        name,
                        key
                    ));
                }
                Action::OpenMacroEditor(name) => {
                    self.macro_editor_open = Some(name);
                }
                Action::ApplyGroup(name) => self.apply_group(&name),
                Action::OverwriteGroup(name) => self.overwrite_group(&name),
                Action::DeleteGroup(name) => {
                    // Double-click delete (as above)
                    let kind = ArmedDelete::Group(name.clone());
                    if self.armed_is(&kind) {
                        self.armed_delete = None;
                        self.delete_group(&name);
                    } else {
                        self.armed_delete = Some((kind, std::time::Instant::now()));
                    }
                }
                Action::RenameGroup => {
                    self.rename_buf = self.group_sel.clone();
                    self.rename = Some(Rename::Group(self.group_sel.clone()));
                }
                Action::GenProtoFull => self.start_proto_full(),
                Action::AddCommand => {
                    self.start_new_command();
                }
            }
        }
    }

    pub(super) fn tab_settings(&mut self, ui: &mut egui::Ui) {
        content_column(ui, CONTENT_W, |ui| {
            widgets::page_header(
                ui,
                t(k::UI_TAB_SETTINGS),
                t(k::UI_HINT_SETTINGS_SUBTITLE),
                |_ui| {},
            );
            egui::ScrollArea::vertical()
                .id_salt("settings_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 10.0;
                    settings_section_header(ui, &t(k::UI_HDR_AUDIO));
                    settings_grid("set_audio", ui, |ui| {
                        // Microphone (renamed from "input device"; empty = system auto-select, takes effect the next time recognition starts)
                        ui.label(t(k::UI_LBL_MICROPHONE));
                        ui.horizontal(|ui| {
                            let sel = if self.selected_device.is_empty() {
                                t(k::UI_OPT_SYSTEM_DEFAULT)
                            } else {
                                self.selected_device.clone()
                            };
                            egui::ComboBox::from_id_salt("device_select")
                                .selected_text(sel)
                                .width(160.0 - 2.0 * ui.spacing().button_padding.x) // ComboBox::width is the minimum of (total width - 2x padding); compensate to an actual width of 160
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.selected_device,
                                        String::new(),
                                        t(k::UI_OPT_SYSTEM_DEFAULT),
                                    );
                                    for d in &self.devices {
                                        ui.selectable_value(
                                            &mut self.selected_device,
                                            d.clone(),
                                            d,
                                        );
                                    }
                                });
                            if widgets::secondary_button(ui, t(k::UI_BTN_REFRESH_DEVICES)).clicked() {
                                self.devices = live::list_input_devices();
                            }
                        });
                        ui.end_row();
                        if self.selected_device != self.settings.device {
                            self.settings.device = self.selected_device.clone();
                            self.persist_settings();
                            // Changing the microphone re-probes system AEC availability (the verdict is **per device**; skipping the re-probe would
                            // attribute the "system" mode's availability to the wrong device)
                            self.spawn_aec_probe();
                        }

                        // -- Recognition --
                    });
                    settings_section_divider(ui);
                    settings_section_header(ui, &t(k::UI_HDR_RECOGNITION));
                    settings_grid("set_recognition", ui, |ui| {
                        ui.label(t(k::UI_LBL_MIN_CONFIDENCE));
                        ui.horizontal(|ui| {
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut self.min_conf_buf)
                                    .hint_text("0.6")
                                    .background_color(theme::FIELD_BG)
                                    .margin(egui::Margin::symmetric(8, 6))
                                    .desired_width(160.0),
                            );
                            let entered =
                                resp.lost_focus() || ui.input(|i| i.key_pressed(egui::Key::Enter));
                            if entered {
                                let entered_text = self.min_conf_buf.trim().to_string();
                                let parsed = if entered_text.is_empty() {
                                    Ok(0.6)
                                } else {
                                    entered_text.parse::<f64>()
                                };
                                match parsed {
                                    Ok(v) if (0.0..=0.9).contains(&v) => {
                                        self.settings.v2_min_conf = v;
                                        self.persist_settings();
                                        self.apply_live_tuning(crate::udkws_v2::EngineOverrides {
                                            min_conf: Some(v),
                                            ..Default::default()
                                        });
                                        self.status =
                                            crate::tfmt!(k::MSG_MIN_CONFIDENCE_APPLIED, v);
                                    }
                                    _ => {
                                        self.min_conf_buf =
                                            format!("{}", self.settings.v2_min_conf);
                                        self.status = t(k::UI_HINT_MIN_CONFIDENCE_RANGE);
                                    }
                                }
                            }
                            ui.label("ⓘ").on_hover_text(t(k::UI_HINT_MIN_CONFIDENCE));
                        });
                        ui.end_row();
                        ui.label(t(k::UI_LBL_REFRACTORY));
                        ui.horizontal(|ui| {
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut self.refr_buf)
                                    .background_color(theme::FIELD_BG)
                                    .margin(egui::Margin::symmetric(8, 6))
                                    .desired_width(160.0),
                            );
                            let entered =
                                resp.lost_focus() || ui.input(|i| i.key_pressed(egui::Key::Enter));
                            if entered {
                                let text = self.refr_buf.trim().to_string();
                                let parsed = if text.is_empty() {
                                    Ok(0.15)
                                } else {
                                    text.parse::<f64>()
                                };
                                match parsed {
                                    Ok(v) if (0.0..=2.0).contains(&v) => {
                                        self.settings.refr_s = v;
                                        self.refr_buf = format!("{}", v);
                                        self.persist_settings();
                                        self.apply_live_tuning(crate::udkws_v2::EngineOverrides {
                                            refr_s: Some(v),
                                            ..Default::default()
                                        });
                                        self.status = crate::tfmt!(k::MSG_REFRACTORY_APPLIED, v);
                                    }
                                    _ => {
                                        self.refr_buf = format!("{}", self.settings.refr_s);
                                        self.status = t(k::UI_HINT_REFRACTORY);
                                    }
                                }
                            }
                        });
                        ui.end_row();
                        ui.label(t(k::UI_LBL_GATE));
                        ui.horizontal(|ui| {
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut self.act_gate_buf)
                                    .background_color(theme::FIELD_BG)
                                    .margin(egui::Margin::symmetric(8, 6))
                                    .desired_width(160.0),
                            );
                            let entered =
                                resp.lost_focus() || ui.input(|i| i.key_pressed(egui::Key::Enter));
                            if entered {
                                let text = self.act_gate_buf.trim().to_string();
                                let parsed = if text.is_empty() {
                                    Ok(-50.0)
                                } else {
                                    text.parse::<f64>()
                                };
                                match parsed {
                                    Ok(v) if (-75.0..=-15.0).contains(&v) => {
                                        self.settings.act_gate_db = v;
                                        self.act_gate_buf = format!("{}", v);
                                        self.persist_settings();
                                        self.apply_live_tuning(crate::udkws_v2::EngineOverrides {
                                            act_db: Some(v),
                                            ..Default::default()
                                        });
                                        self.status = crate::tfmt!(k::MSG_GATE_APPLIED, v);
                                    }
                                    _ => {
                                        self.act_gate_buf =
                                            format!("{}", self.settings.act_gate_db);
                                        self.status = t(k::UI_HINT_GATE_RANGE);
                                    }
                                }
                            }
                        });
                        ui.end_row();
                        ui.label(t(k::UI_CHK_AUTO_GATE));
                        ui.horizontal(|ui| {
                            let mut auto = self.settings.act_gate_auto;
                            if widgets::checkbox(ui, &mut auto, "").changed() {
                                self.settings.act_gate_auto = auto;
                                self.persist_settings();
                                self.apply_live_tuning(crate::udkws_v2::EngineOverrides {
                                    auto_gate: Some(auto),
                                    ..Default::default()
                                });
                                self.status = if self.ctx.is_some() {
                                    t(k::MSG_SAVED_LIVE)
                                } else {
                                    t(k::MSG_SAVED_NEXT_START)
                                };
                            }
                            if auto {
                                ui.weak(t(k::UI_HINT_GATE_MANUAL_START));
                            }
                        });
                        ui.end_row();
                        ui.label(t(k::UI_CHK_NOISE_MODEL))
                            .on_hover_text(t(k::UI_HINT_NOISE_MODEL));
                        ui.horizontal(|ui| {
                            let mut n = self.settings.noise_model;
                            if widgets::checkbox(ui, &mut n, "").changed() {
                                self.confirm = Some(Confirm::NoiseModel { enable: n });
                            }
                        });
                        ui.end_row();
                        // "Optimise recognition" has moved to the "Experimental" section at the end of the page.

                        // -- General --
                    });
                    settings_section_divider(ui);
                    settings_section_header(ui, &t(k::UI_HDR_GENERAL));
                    settings_grid("set_general", ui, |ui| {
                        ui.label(t(k::UI_LBL_LANGUAGE));
                        ui.horizontal(|ui| {
                            let lang_dir = crate::exe_dir()
                                .map(|d| d.join("lang"))
                                .unwrap_or_else(|| std::path::PathBuf::from("lang"));
                            let langs = crate::lang::available(&lang_dir);
                            let mut sel = self.settings.language.clone();
                            egui::ComboBox::from_id_salt("language_select")
                                .selected_text(lang_label(&sel))
                                .width(160.0 - 2.0 * ui.spacing().button_padding.x) // ComboBox::width is the minimum of (total width - 2x padding); compensate to an actual width of 160
                                .show_ui(ui, |ui| {
                                    for l in &langs {
                                        ui.selectable_value(
                                            &mut sel,
                                            l.clone(),
                                            lang_label(l),
                                        );
                                    }
                                });
                            if sel != self.settings.language {
                                self.settings.language = sel.clone();
                                crate::lang::set_language(&sel, &lang_dir);
                                self.min_conf_buf = format!("{}", self.settings.v2_min_conf);
                                self.persist_settings();
                            }
                        });
                        ui.end_row();

                        ui.label(t(k::UI_LBL_THEME_COLOR));
                        ui.horizontal(|ui| {
                            let current = theme::accent();
                            let mut rgb = self
                                .settings
                                .accent
                                .unwrap_or([current.r(), current.g(), current.b()]);
                            let before = rgb;
                            egui::color_picker::color_edit_button_srgb(ui, &mut rgb)
                                .on_hover_text(t(k::UI_LBL_THEME_COLOR));
                            if rgb != before {
                                self.settings.accent = Some(rgb);
                                theme::set_accent(crate::accent::from_accent(rgb));
                                theme::install(ui.ctx());
                                self.accent_dirty = true;
                            }
                            let mut follow = self.settings.accent.is_none();
                            if widgets::checkbox(ui, &mut follow, &t(k::UI_OPT_FOLLOW_SYSTEM))
                                .changed()
                            {
                                if follow {
                                    self.settings.accent = None;
                                    theme::set_accent(self.last_system_accent);
                                } else {
                                    self.settings.accent = Some(rgb);
                                    theme::set_accent(crate::accent::from_accent(rgb));
                                }
                                theme::install(ui.ctx());
                                self.accent_dirty = false;
                                self.persist_settings();
                            }
                        });
                        ui.end_row();

                        ui.label(t(k::UI_BTN_CHECK_UPDATE));
                        ui.horizontal(|ui| {
                            let mut on = self.settings.update_check_enabled;
                            if widgets::checkbox(ui, &mut on, "").changed() {
                                self.settings.update_check_enabled = on;
                                self.persist_settings();
                            }
                        });
                        ui.end_row();

                        // -- Key HUD (semi-transparent key-state overlay) --
                        ui.label(t(k::UI_LBL_HUD));
                        ui.horizontal(|ui| {
                            let mut on = self.settings.hud_enabled;
                            if widgets::checkbox(ui, &mut on, "").changed() {
                                self.settings.hud_enabled = on;
                                // sync_hud saves the edit rectangle before dropping the handle.
                                self.sync_hud();
                                self.persist_settings();
                                self.status = t(k::MSG_SAVED_LIVE);
                            }
                        });
                        ui.end_row();

                        ui.label(t(k::UI_LBL_HUD_EDIT));
                        ui.horizontal(|ui| {
                            let mut edit = self.settings.hud_edit;
                            let resp = widgets::checkbox_enabled(
                                ui,
                                &mut edit,
                                "",
                                self.settings.hud_enabled,
                            );
                            if resp.changed() {
                                self.settings.hud_edit = edit;
                                crate::hud::set_edit_mode(edit);
                                if !edit {
                                    self.remember_hud_rect();
                                    self.persist_settings();
                                }
                                self.status = t(k::MSG_SAVED_LIVE);
                            }
                            ui.weak(t(k::UI_HINT_HUD_EDIT));
                        });
                        ui.end_row();

                        ui.label(t(k::UI_LBL_HUD_OPACITY));
                        ui.horizontal(|ui| {
                            let mut op = self.settings.hud_opacity as f32;
                            let resp = widgets::slider(ui, &mut op, 0.3, 0.9, 160.0);
                            if resp.changed() {
                                self.settings.hud_opacity = op as f64;
                                crate::hud::set_opacity(op);
                            }
                            if resp.drag_stopped() || resp.clicked() {
                                self.persist_settings();
                            }
                        });
                        ui.end_row();

                        // -- Keys --
                    });
                    settings_section_divider(ui);
                    settings_section_header(ui, &t(k::UI_HDR_KEYS));
                    settings_grid("set_keys", ui, |ui| {
                        ui.label(t(k::UI_LBL_VOICE_TOGGLE));
                        ui.horizontal(|ui| {
                            let prev = self.settings.voice_toggle_cmd.clone();
                            egui::ComboBox::from_id_salt("voice_toggle_cmd")
                                .selected_text(if prev.is_empty() {
                                    t(k::UI_OPT_DISABLED)
                                } else {
                                    format!("「{}」", self.cmd_display(&prev))
                                })
                                .width(160.0 - 2.0 * ui.spacing().button_padding.x)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.settings.voice_toggle_cmd,
                                        String::new(),
                                        t(k::UI_OPT_DISABLED),
                                    );
                                    let mut entries: Vec<(String, String)> = self
                                        .cfg
                                        .get("commands")
                                        .and_then(|v| v.as_object())
                                        .map(|o| {
                                            o.iter()
                                                .map(|(id, c)| {
                                                    let d = c
                                                        .get("phrase")
                                                        .and_then(|v| v.as_str())
                                                        .filter(|s| !s.is_empty())
                                                        .unwrap_or(id)
                                                        .to_string();
                                                    (id.clone(), d)
                                                })
                                                .collect()
                                        })
                                        .unwrap_or_default();
                                    entries.sort_by(|a, b| a.1.cmp(&b.1));
                                    for (id, display) in entries {
                                        ui.selectable_value(
                                            &mut self.settings.voice_toggle_cmd,
                                            id.clone(),
                                            format!("「{display}」"),
                                        );
                                    }
                                })
                                .response
                                .on_hover_text(t(k::UI_HINT_VOICE_TOGGLE));
                            if self.settings.voice_toggle_cmd != prev {
                                self.persist_settings();
                                if self.ctx.is_some() {
                                    self.restart_capture_async(&t(k::MSG_VOICE_TOGGLE_CHANGED));
                                } else if self.proc_rx.is_some() {
                                    self.reload_pending = true;
                                }
                                self.log(&crate::tfmt!(
                                    "voice toggle -> {}",
                                    if self.settings.voice_toggle_cmd.is_empty() {
                                        t(k::UI_OPT_DISABLED)
                                    } else {
                                        format!(
                                            "「{}」",
                                            self.cmd_display(&self.settings.voice_toggle_cmd)
                                        )
                                    }
                                ));
                            }
                        });
                        ui.end_row();
                        ui.label(t(k::UI_LBL_KEY_TOGGLE));
                        ui.horizontal(|ui| {
                            if self.capture_hotkey {
                                ui.colored_label(theme::WARNING, t(k::UI_HINT_PRESS_KEY));
                            } else {
                                let hk = if self.settings.hotkey.is_empty() {
                                    t(k::UI_OPT_NOT_SET)
                                } else {
                                    self.settings.hotkey.clone()
                                };
                                if widgets::secondary_button(ui, hk).clicked() {
                                    self.capture_hotkey = true;
                                }
                            }
                            if self.capture_hotkey {
                                if widgets::secondary_button(ui, t(k::UI_BTN_CANCEL)).clicked() {
                                    self.capture_hotkey = false;
                                    self.status = t(k::MSG_KEY_CAPTURE_CANCELLED);
                                }
                            } else if widgets::secondary_button(ui, t(k::UI_BTN_CLEAR)).clicked() {
                                self.settings.hotkey.clear();
                                self.apply_hotkey();
                                self.persist_settings();
                            }
                        });
                        ui.end_row();
                        ui.label(t(k::UI_LBL_TRIGGER_MODE));
                        ui.horizontal(|ui| {
                            let mut mode = self.settings.hotkey_mode;
                            egui::ComboBox::from_id_salt("hotkey_mode_select")
                                .selected_text(match mode {
                                    1 => t(k::UI_OPT_HOLD_PAUSE),
                                    2 => t(k::UI_OPT_HOLD_TALK),
                                    _ => t(k::UI_OPT_PRESS_TOGGLE),
                                })
                                .width(160.0 - 2.0 * ui.spacing().button_padding.x)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut mode, 0, t(k::UI_OPT_PRESS_TOGGLE));
                                    ui.selectable_value(&mut mode, 1, t(k::UI_OPT_HOLD_PAUSE));
                                    ui.selectable_value(&mut mode, 2, t(k::UI_OPT_HOLD_TALK));
                                });
                            if mode != self.settings.hotkey_mode {
                                self.settings.hotkey_mode = mode;
                                self.persist_settings();
                                self.apply_hotkey();
                            }
                        });
                        ui.end_row();
                        ui.label(t(k::UI_LBL_KEY_MODE));
                        ui.horizontal(|ui| {
                            let mut v = self.settings.input_mode;
                            let label = match v {
                                crate::keys::MODE_STANDARD => t(k::UI_OPT_STANDARD),
                                crate::keys::MODE_BACKGROUND => t(k::UI_OPT_BACKGROUND),
                                crate::keys::MODE_SCANCODE => t(k::UI_OPT_COMPAT1_SCANCODE),
                                crate::keys::MODE_VIRTUALKEY => t(k::UI_OPT_COMPAT2_VK),
                                _ => t(k::UI_OPT_COMPAT3_LEGACY),
                            };
                            egui::ComboBox::from_id_salt("input_mode")
                                .selected_text(label)
                                .width(160.0 - 2.0 * ui.spacing().button_padding.x) // ComboBox::width is the minimum of (total width - 2x padding); compensate to an actual width of 160
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut v,
                                        crate::keys::MODE_STANDARD,
                                        t(k::UI_OPT_STANDARD),
                                    );
                                    ui.selectable_value(
                                        &mut v,
                                        crate::keys::MODE_BACKGROUND,
                                        t(k::UI_OPT_BACKGROUND),
                                    );
                                    ui.selectable_value(
                                        &mut v,
                                        crate::keys::MODE_SCANCODE,
                                        t(k::UI_OPT_COMPAT1_SCANCODE),
                                    );
                                    ui.selectable_value(
                                        &mut v,
                                        crate::keys::MODE_VIRTUALKEY,
                                        t(k::UI_OPT_COMPAT2_VK),
                                    );
                                    ui.selectable_value(
                                        &mut v,
                                        crate::keys::MODE_LEGACY,
                                        t(k::UI_OPT_COMPAT3_LEGACY),
                                    );
                                });
                            if v != self.settings.input_mode {
                                self.settings.input_mode = v;
                                crate::keys::set_input_mode(v);
                                self.persist_settings();
                                self.status = t(k::MSG_KEY_MODE_SWITCHED);
                            }
                        });
                        ui.end_row();

                        ui.label(t(k::UI_LBL_GAME_WINDOW));
                        ui.horizontal(|ui| {
                            let sel = if self.settings.target_window.is_empty() {
                                t(k::UI_OPT_ANY_WINDOW)
                            } else {
                                self.settings.target_window.clone()
                            };
                            egui::ComboBox::from_id_salt("target_window")
                                .selected_text(sel)
                                .width(160.0 - 2.0 * ui.spacing().button_padding.x) // ComboBox::width is the minimum of (total width - 2x padding); compensate to an actual width of 160
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut self.settings.target_window,
                                        String::new(),
                                        t(k::UI_OPT_ANY_WINDOW),
                                    );
                                    for t in &self.window_list {
                                        ui.selectable_value(
                                            &mut self.settings.target_window,
                                            t.clone(),
                                            t,
                                        );
                                    }
                                });
                            if widgets::secondary_button(ui, t(k::UI_BTN_REFRESH_WINDOWS)).clicked() {
                                self.window_list = crate::keys::list_window_titles();
                            }
                            if self.settings.target_window != self.last_target_window {
                                crate::keys::set_target_window(&self.settings.target_window);
                                self.last_target_window = self.settings.target_window.clone();
                                self.persist_settings();
                            }
                        });
                        ui.end_row();
                        // The pause hotkey and the voice toggle both live on the home page ("key toggle" and
                        // "voice toggle"); the forced-modifier requirement is gone (single keys are allowed). Not repeated here.

                    });
                    settings_section_divider(ui);
                    settings_section_header(ui, &t(k::UI_HDR_EXPERIMENTAL));
                    settings_grid("set_experimental", ui, |ui| {
                        // Optimise recognition: per-frame cross-dimension mean removal in the front-end log-mel (dropping c0),
                        // cancelling the additive constant that gain and distance introduce in the log domain.
                        // ⚠ Both enabling and disabling require regenerating the templates: the cache version includes this switch,
                        // so the two states never share a cache and a full rebuild happens at load time in either direction.
                        // The rebuild is deliberately not done on the spot: frame_mean_norm() is a OnceLock with no setter, so the
                        // front end cannot change within a process -- recomputing here would only reuse the old one (wasted work).
                        ui.label(t(k::UI_CHK_BOOST_RECOGNITION));
                        ui.horizontal(|ui| {
                            // The checkbox renders from a local copy: cancelling the confirmation rolls the settings value back on the next frame.
                            let mut b = self.settings.frame_mean_norm;
                            if widgets::checkbox(ui, &mut b, "").changed() {
                                self.confirm = Some(Confirm::BoostRecognition { enable: b });
                            }
                        });
                        ui.end_row();
                        // Response speed: a drag bar with four discrete steps (plus 0).
                        ui.label(t(k::UI_LBL_RESPONSIVENESS));
                        ui.horizontal(|ui| {
                            let (tw, th) = (160.0_f32, 20.0_f32);
                            let hpad = 5.0_f32;
                            let (rect, resp) = ui.allocate_exact_size(
                                egui::vec2(tw, th),
                                egui::Sense::click_and_drag(),
                            );
                            let (tl, tr) = (rect.left(), rect.right());
                            let x0 = tl + hpad;
                            let x1 = tr - hpad;
                            let mid = rect.center().y;
                            let levels = super::IDENT_FWD_LEVELS;
                            let idx = levels
                                .iter()
                                .position(|v| (v - self.settings.ident_fwd_sec).abs() < 1e-9)
                                .unwrap_or(2);
                            let ratio = idx as f32 / (levels.len() - 1) as f32;
                            let hx = x0 + ratio * (x1 - x0);
                            {
                                let p = ui.painter();
                                let track = |l: f32, r: f32| {
                                    egui::Rect::from_min_max(
                                        egui::pos2(l, mid - 2.0),
                                        egui::pos2(r, mid + 2.0),
                                    )
                                };
                                p.rect_filled(
                                    track(tl, tr),
                                    egui::CornerRadius::same(2),
                                    theme::BORDER,
                                );
                                p.rect_filled(
                                    track(tl, hx),
                                    egui::CornerRadius::same(2),
                                    theme::accent(),
                                );
                                let hw = if resp.hovered() || resp.dragged() {
                                    10.0
                                } else {
                                    8.0
                                };
                                let handle = egui::Rect::from_center_size(
                                    egui::pos2(hx, mid),
                                    egui::vec2(hw, 16.0),
                                );
                                p.rect_filled(
                                    handle,
                                    egui::CornerRadius::same(2),
                                    theme::SURFACE,
                                );
                                p.rect_stroke(
                                    handle,
                                    egui::CornerRadius::same(2),
                                    egui::Stroke::new(1.0, theme::CONTROL_BORDER_HOVER),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            if resp.dragged() || resp.clicked() {
                                if let Some(pos) = resp.interact_pointer_pos() {
                                    let f = ((pos.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
                                    let i = (f * (levels.len() - 1) as f32).round() as usize;
                                    self.settings.ident_fwd_sec = levels[i.min(levels.len() - 1)];
                                }
                            }
                            if resp.drag_stopped() || resp.clicked() {
                                self.persist_settings();
                                self.status = t(k::MSG_SAVED_RESTART_REBUILD);
                            }
                            resp.on_hover_text(t(k::UI_HINT_RESPONSIVENESS));
                            // Value sits right where the old "slow" label was.
                            ui.label(
                                egui::RichText::new(format!(
                                    "{:.0} ms",
                                    self.settings.ident_fwd_sec * 1000.0
                                ))
                                .size(12.0)
                                .color(theme::MUTED),
                            );
                        });
                        ui.end_row();
                        ui.label(t(k::UI_CHK_NONVOICE_REJECT));
                        ui.horizontal(|ui| {
                            let mut vad = self.settings.vad_gate;
                            if widgets::checkbox(ui, &mut vad, "").changed() {
                                self.settings.vad_gate = vad;
                                self.persist_settings();
                                self.status = t(k::MSG_SAVED_RESTART);
                            }
                        });
                        ui.end_row();
                        ui.label(t(k::UI_CHK_SPEAKER_VERIFY));
                        ui.horizontal(|ui| {
                            let available = crate::sv::model_available();
                            // With the optional model missing the checkbox is
                            // disabled and shown empty, not checked-but-disabled.
                            let mut sv = available && self.settings.sv_gate;
                            if widgets::checkbox_enabled(ui, &mut sv, "", available).changed()
                            {
                                self.settings.sv_gate = sv;
                                self.persist_settings();
                                self.status = t(k::MSG_SAVED_RESTART);
                            }
                        });
                        ui.end_row();

                        ui.label(t(k::UI_LBL_AEC));
                        ui.horizontal(|ui| {
                            let mut mode = self.settings.aec_mode;
                            let sys_ok = self
                                .aec_probe
                                .as_ref()
                                .map(|p| p.aec_selectable())
                                .unwrap_or(true);
                            egui::ComboBox::from_id_salt("aec_mode_select")
                                .selected_text(match mode {
                                    1 => t(k::UI_OPT_SYSTEM),
                                    3 => t(k::UI_OPT_SONORA),
                                    _ => t(k::UI_OPT_OFF),
                                })
                                .width(160.0 - 2.0 * ui.spacing().button_padding.x) // ComboBox::width is the minimum of (total width - 2x padding); compensate to an actual width of 160
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut mode, 0, t(k::UI_OPT_OFF));
                                    let lab = ui.add_enabled(
                                        sys_ok,
                                        egui::SelectableLabel::new(mode == 1, t(k::UI_OPT_SYSTEM)),
                                    );
                                    if lab.clicked() {
                                        mode = 1;
                                    }
                                    ui.selectable_value(&mut mode, 3, t(k::UI_OPT_SONORA));
                                });
                            if mode != self.settings.aec_mode {
                                self.settings.aec_mode = mode;
                                self.persist_settings();
                                self.status = t(k::MSG_AEC_SAVED);
                            }
                            if let Some(crate::comm::AecVerdict::Unknown) =
                                self.aec_probe.as_ref().map(|p| p.aec_verdict())
                            {
                                ui.weak(t(k::MSG_AEC_UNKNOWN));
                            }
                        });
                        ui.end_row();
                    });
                    ui.add_space(14.0);
                    ui.separator();
                    ui.add_space(10.0);

                    // -- Bottom helper (clearly separated from the settings groups) --
                    ui.add_space(16.0);
                    if widgets::secondary_button(ui, t(k::UI_TTL_ABOUT)).clicked() {
                        self.tab = Tab::About;
                    }
                });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmd_rows_sort_by_name_and_numeric_recs() {
        let mk = |id: &str, disp: &str, recs: usize| CmdRow {
            name: id.into(),
            display: disp.into(),
            key: "W".into(),
            enabled: true,
            recs,
            mode: "tap".into(),
            multi: false,
        };
        let ids = |r: &[CmdRow]| r.iter().map(|x| x.name.clone()).collect::<Vec<_>>();
        let mut rows = vec![
            mk("cmd3", "Banana", 2),
            mk("cmd1", "apple", 10),
            mk("cmd2", "Cherry", 9),
        ];
        sort_cmd_rows(&mut rows, CmdCol::Name, false);
        assert_eq!(
            ids(&rows),
            vec!["cmd1", "cmd3", "cmd2"],
            "name ascending, case-insensitive"
        );
        sort_cmd_rows(&mut rows, CmdCol::Recs, false);
        assert_eq!(
            ids(&rows),
            vec!["cmd3", "cmd2", "cmd1"],
            "recording counts: 2 < 9 < 10 (numeric order)"
        );
        sort_cmd_rows(&mut rows, CmdCol::Recs, true);
        assert_eq!(ids(&rows), vec!["cmd1", "cmd2", "cmd3"]);
    }
}
