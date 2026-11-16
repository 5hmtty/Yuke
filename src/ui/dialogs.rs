use super::*;
use super::{theme, widgets};
use crate::i18n_keys::k;
use crate::lang::t;
use eframe::egui;

/// Remove first, then insert, and **decrement the insert index by 1 when `from < insert`**: removing the source row shifts every later index down by one;
/// without that correction the row lands one slot past the target (the classic off-by-one in drag reordering).
/// Out-of-range payloads are ignored (defensive against illegal payloads).
pub(super) fn reorder_rows<T>(rows: &mut Vec<T>, from: usize, insert: usize) {
    if from >= rows.len() {
        return;
    }
    let moved = rows.remove(from);
    let ins = if from < insert { insert - 1 } else { insert };
    rows.insert(ins.min(rows.len()), moved);
}

pub(super) fn macro_line_err_text(e: &crate::config::MacroLineErr) -> String {
    use crate::config::MacroLineErr as E;
    match e {
        E::MissingKey { act } => crate::lang::tf(k::ERR_MACRO_MISSING_KEY, &[("{act}", act)]),
        E::BadWait { arg } if arg.is_empty() => t(k::ERR_MACRO_MISSING_MS).to_string(),
        E::BadWait { arg } => crate::lang::tf(k::ERR_MACRO_BAD_MS, &[("{arg}", arg)]),
        E::WaitOverLimit { max, .. } => {
            crate::lang::tf(k::ERR_MACRO_MS_OVER, &[("{max}", &max.to_string())])
        }
        E::UnknownAction { act } => crate::lang::tf(k::ERR_MACRO_UNKNOWN_ACTION, &[("{act}", act)]),
    }
}

/// Append a run of hints **to the right of the last button** (pass them in visual left-to-right order).

/// Compact, auto-sized dialog: a muted title, the body in a centred light container,
/// and the footer buttons (right-aligned) below that container.
fn dialog_shell(
    ctx: &egui::Context,
    id: &str,
    title: &str,
    width: f32,
    footer: DialogFooter,
    body: impl FnOnce(&mut egui::Ui) -> bool, // true = Enter triggered the confirm action
) -> DialogChoice {
    let mut choice = DialogChoice::None;
    egui::Window::new(title)
        .id(egui::Id::new(id))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .default_width(width)
        .default_height(120.0)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .min_width(width)
        .max_width(width)
        .show(ctx, |ui| {
            ui.set_width(width);
            ui.label(
                egui::RichText::new(title)
                    .size(14.0)
                    .strong()
                    .color(theme::MUTED),
            );
            ui.add_space(8.0);
            // No fill: just an invisible auto-height grouping container.
            egui::Frame::NONE
                .inner_margin(egui::Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    ui.set_width((width - 24.0).max(120.0));
                    if body(ui) {
                        choice = DialogChoice::Confirm;
                    }
                });
            ui.add_space(10.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                match footer {
                    DialogFooter::Single(label) => {
                        if widgets::secondary_button(ui, &label).clicked() {
                            choice = DialogChoice::Cancel;
                        }
                    }
                    DialogFooter::ConfirmCancel {
                        confirm,
                        enabled,
                        cancel,
                    } => {
                        if widgets::primary_button_enabled(ui, &confirm, enabled).clicked() {
                            choice = DialogChoice::Confirm;
                        }
                        if widgets::secondary_button(ui, &cancel).clicked() {
                            choice = DialogChoice::Cancel;
                        }
                    }
                }
            });
        });
    choice
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DialogChoice {
    None,
    Confirm,
    Cancel,
}

enum DialogFooter {
    Single(String),
    ConfirmCancel {
        confirm: String,
        enabled: bool,
        cancel: String,
    },
}

/// Fixed-width, right-aligned label cell for the edit page grid: colons line up and the
/// widest label starts at the content's left edge.
fn edit_label(ui: &mut egui::Ui, text: &str, width: f32) {
    ui.allocate_ui_with_layout(
        egui::vec2(width, 20.0),
        egui::Layout::right_to_left(egui::Align::Center),
        |ui| {
            ui.label(egui::RichText::new(text).size(13.0).color(theme::TEXT));
        },
    );
}

/// One candidate row in the mutex panel (hoisted to module level so the sorting pure function is directly testable).
pub(super) struct MutexRow {
    pub id: String,
    pub display: String,
    pub mode: String,
    pub key: String,
}

/// Sort key for mutex-panel candidate rows (only one variant matches at a time, so cross-variant comparison never happens).
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum MutexKey {
    Name(String),
    Mode(String),
    Key(String),
}

/// Pinning is **a group**, not the first field of the key: folding it into the key would flip pinned rows to the bottom under a descending sort.
/// Implementation: split into two passes by checked state, sort each, then concatenate.

/// ⚠ Chinese names compare by **Unicode code point** (UTF-8 byte order), **not** by pinyin: the project has no pinyin table and
/// will not add a dependency for sorting. When mixed, Latin letters sort before CJK characters.
fn sort_mutex_rows(
    rows: &mut Vec<MutexRow>,
    checked: &std::collections::BTreeSet<String>,
    pin_checked: bool,
    col: MutexCol,
    desc: bool,
) {
    let key_of = |r: &MutexRow| match col {
        MutexCol::Name => MutexKey::Name(r.display.to_lowercase()),
        MutexCol::Mode => MutexKey::Mode(r.mode.clone()),
        MutexCol::Key => MutexKey::Key(r.key.to_lowercase()),
    };
    let tie_of = |r: &MutexRow| r.id.clone();
    if !pin_checked {
        sort_table_rows(rows, desc, key_of, tie_of);
        return;
    }
    let (mut on, mut off): (Vec<MutexRow>, Vec<MutexRow>) =
        rows.drain(..).partition(|r| checked.contains(&r.id));
    sort_table_rows(&mut on, desc, &key_of, &tie_of);
    sort_table_rows(&mut off, desc, &key_of, &tie_of);
    on.extend(off);
    *rows = on;
}

/// Sort key for the recording table. ⚠ Duration uses **integer milliseconds**: `dur_s` is `f32` and `f32` does not implement `Ord`
/// (NaN), so using it directly does not compile; converting to an integer also settles precision.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum RecKey {
    File(String),
    Source(u8),
    Length(u64),
    Time(String),
}

fn sort_rec_rows(rows: &mut Vec<crate::recordings::CmdRecording>, col: RecCol, desc: bool) {
    let key_of = |r: &crate::recordings::CmdRecording| match col {
        RecCol::File => RecKey::File(r.file.to_lowercase()),
        RecCol::Source => RecKey::Source(match r.kind {
            crate::recordings::RecKind::Active => 0,
            crate::recordings::RecKind::Learned => 1,
        }),
        RecCol::Length => RecKey::Length((r.dur_s * 1000.0).round().max(0.0) as u64),
        RecCol::Time => RecKey::Time(r.ts.clone()),
    };
    sort_table_rows(rows, desc, key_of, |r| r.file.clone());
}

impl ViqApp {
    pub(super) fn pron_edit_page(&mut self, ui: &mut egui::Ui) {
        let Some(cmd) = self.pron_open.clone() else {
            return;
        };
        let phrase = self
            .cfg
            .get("commands")
            .and_then(|v| v.get(&cmd))
            .and_then(|c| c.get("phrase"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&cmd)
            .to_string();
        let title = if self.pron_new {
            t(k::UI_TTL_NEW_CMD)
        } else {
            t(k::UI_TTL_EDIT_CMD)
        };
        let covered = self.proto_cover.contains(&cmd);
        let subtitle = format!(
            "{} · id: {cmd} · {}",
            if self.pron_new {
                phrase.clone()
            } else {
                crate::tfmt!(k::UI_TTL_CMD, phrase)
            },
            if covered {
                t(k::UI_BADGE_TEMPLATE_READY)
            } else {
                t(k::UI_BADGE_TEMPLATE_MISSING)
            }
        );
        // Right-click anywhere on the edit page goes back (the Commands tab also does).
        // While a macro/mutex popup is open, its clicks must not close the page behind it.
        let popup_open = self.macro_editor_open.is_some() || self.mutex_editor_open.is_some();
        let right_click_back = !popup_open
            && ui.input(|i| {
                i.pointer.secondary_clicked()
                    && i.pointer
                        .interact_pos()
                        .is_some_and(|p| ui.max_rect().contains(p))
            });
        ui.label(
            egui::RichText::new(&title)
                .size(18.0)
                .strong()
                .color(theme::TEXT),
        );
        ui.add(
            egui::Label::new(
                egui::RichText::new(&subtitle)
                    .size(12.0)
                    .color(theme::MUTED),
            )
            .truncate(),
        )
        .on_hover_text(&subtitle);
        ui.add_space(12.0);

        egui::ScrollArea::vertical()
            .id_salt("pron_edit_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                self.pron_edit_ui(ui, &cmd);
            });

        if self.pron_open.is_some() && right_click_back {
            self.leave_edit_page();
        }
    }

    /// Leave the edit page: commit buffered fields, finish a new command, then close.
    pub(super) fn leave_edit_page(&mut self) {
        if let Some(cmd) = self.pron_open.clone() {
            self.flush_pron_edit(&cmd);
            self.close_edit_popup();
        }
    }

    /// Commit the edit page's buffered fields (name, key, tap duration) in one write.
    /// The other controls persist immediately; this covers what is only committed on blur/Enter.
    fn flush_pron_edit(&mut self, cmd: &str) -> bool {
        let mut changed = false;
        if self.pron_new {
            let name = self.add_phrase.trim().to_string();
            if !name.is_empty() && name != self.cmd_field_str(cmd, "phrase") {
                self.set_cmd_field(cmd, "phrase", serde_json::Value::String(name));
                changed = true;
            }
        }
        let mode = self.cmd_field_str(cmd, "mode");
        if mode != "macro" {
            let key = self.key_edit.trim().to_uppercase();
            if !key.is_empty() && key != self.cmd_field_str(cmd, "key") {
                self.set_cmd_field(cmd, "key", serde_json::Value::String(key.clone()));
                self.key_edit = key;
                changed = true;
            }
        }
        if mode == "tap"
            && self.tap_hold_for.as_deref() == Some(cmd)
            && !self.tap_hold_buf.trim().is_empty()
        {
            if let Ok(v) = self.tap_hold_buf.trim().parse::<u32>() {
                let ms = v.clamp(1, 1000);
                let cur = self
                    .cfg
                    .get("commands")
                    .and_then(|v| v.get(cmd))
                    .and_then(|c| c.get("tap_hold_ms"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(30) as u32;
                if ms != cur {
                    self.set_cmd_field(cmd, "tap_hold_ms", serde_json::json!(ms));
                    changed = true;
                }
            }
        }
        if changed {
            self.persist_cfg();
        }
        changed
    }

    fn pron_edit_ui(&mut self, ui: &mut egui::Ui, cmd: &str) {
        enum Action {
            Play(String),
            DelRec(String),
            StartRec,
            StopRec,
            CaptureKey,
            SaveKey(String),
            SetModKey(String),
            ClearKey,
            GenProtoSingle,
            LaunchOsk(String),
            SetMode(String),    // Trigger mode, four states (tap/toggle/macro/hold)
            SetHoldRepeat(u32), // Hold route: 0 = hold, > 0 = repeat-press interval (ms)
            SetTapHold(u32),    // Tap mode: key-down duration (ms)
            SaveAll,
            Leave,
        }
        let mut actions: Vec<Action> = Vec::new();
        let phrase = self
            .cfg
            .get("commands")
            .and_then(|v| v.get(cmd))
            .and_then(|c| c.get("phrase"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(cmd)
            .to_string();
        let cur_mode = self
            .cfg
            .get("commands")
            .and_then(|v| v.get(cmd))
            .and_then(|c| c.get("mode"))
            .and_then(|v| v.as_str())
            .unwrap_or("tap")
            .to_string();
        let is_passcode = self.settings.voice_toggle_cmd == cmd;

        let is_new = self.pron_new;
        let cfg_phrase = self
            .cfg
            .get("commands")
            .and_then(|v| v.get(cmd))
            .and_then(|c| c.get("phrase"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let mut save_name = false;
        let mut mode_sel = cur_mode.clone();
        let label_font = egui::FontId::proportional(13.0);
        let label_w = [
            t(k::UI_LBL_NAME),
            t(k::UI_LBL_TRIGGER_MODE),
            t(k::UI_LBL_HOLD_REPEAT),
            t(k::UI_LBL_KEY_MAPPING),
        ]
        .into_iter()
        .map(|s| {
            ui.fonts(|f| {
                f.layout_no_wrap(s, label_font.clone(), theme::TEXT)
                    .size()
                    .x
            })
        })
        .fold(0.0_f32, f32::max)
        .ceil();
        ui.horizontal(|ui| {
            ui.add_space(16.0);
            ui.vertical(|ui| {
                egui::Grid::new("cmd_edit_basic")
                    .num_columns(2)
                    .spacing([12.0, 8.0])
                    .show(ui, |ui| {
                if is_new {
                    edit_label(ui, &t(k::UI_LBL_NAME), label_w);
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.add_phrase)
                                .desired_width(220.0)
                                .background_color(theme::FIELD_BG)
                                .margin(egui::Margin::symmetric(8, 6))
                                .hint_text(t(k::UI_HINT_NAME_EXAMPLE)),
                        );
                        if self.pron_new_focus {
                            resp.request_focus();
                            self.pron_new_focus = false;
                        }
                        let typed = self.add_phrase.trim().to_string();
                        if !typed.is_empty()
                            && typed != cfg_phrase
                            && (resp.lost_focus()
                                || ui.input(|i| i.key_pressed(egui::Key::Enter)))
                        {
                            save_name = true;
                        }
                        ui.weak(t(k::UI_HINT_NAME_ENTER));
                    });
                    ui.end_row();
                }

                edit_label(ui, &t(k::UI_LBL_TRIGGER_MODE), label_w);
                ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt(format!("mode_select_{cmd}"))
                .selected_text(mode_label(&mode_sel))
                .width(110.0)
                .show_ui(ui, |ui| {
                    // Tap (default)
                    ui.selectable_value(&mut mode_sel, "tap".to_string(), t(k::UI_OPT_TAP));
                    // Hold-to-toggle: not offered for passcode pronunciations (mute semantics conflict with toggle; boundary 4)
                    if !is_passcode {
                        ui.selectable_value(
                            &mut mode_sel,
                            "toggle".to_string(),
                            t(k::UI_OPT_TOGGLE_PRESS),
                        );
                    }
                    // Macro: also not offered for passcode pronunciations (a passcode means zero key output, which contradicts a macro)
                    if !is_passcode {
                        ui.selectable_value(&mut mode_sel, "macro".to_string(), t(k::UI_OPT_MACRO));
                        ui.selectable_value(
                            &mut mode_sel,
                            "hold".to_string(),
                            t(k::UI_OPT_HOLD_ROUTE),
                        );
                    }
                });
            if cur_mode == "macro" {
                if widgets::secondary_button(ui, t(k::UI_TTL_MACRO_EDITOR)).clicked()
                    && self.macro_editor_open.as_deref() != Some(cmd)
                {
                    self.macro_editor_open = Some(cmd.to_string());
                    self.macro_edit_for = None; // Force the buffer to reload for this command
                }
            }
            if mode_sel == "tap" {
                let cur = self
                    .cfg
                    .get("commands")
                    .and_then(|v| v.get(cmd))
                    .and_then(|c| c.get("tap_hold_ms"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(30) as u32;
                if self.tap_hold_for.as_deref() != Some(cmd) {
                    self.tap_hold_for = Some(cmd.to_string());
                    self.tap_hold_buf = cur.to_string();
                }
                let resp = ui
                    .add(
                        egui::TextEdit::singleline(&mut self.tap_hold_buf)
                            .desired_width(64.0)
                            .background_color(theme::FIELD_BG)
                            .margin(egui::Margin::symmetric(8, 6)),
                    )
                    .on_hover_text(t(k::UI_HINT_TAP_HOLD));
                let enter = resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if resp.lost_focus() || enter {
                    match self.tap_hold_buf.trim().parse::<u32>() {
                        Ok(v) => {
                            let ms = v.clamp(1, 1000);
                            self.tap_hold_buf = ms.to_string();
                            if ms != cur {
                                actions.push(Action::SetTapHold(ms));
                            }
                        }
                        Err(_) => self.tap_hold_buf = cur.to_string(),
                    }
                }
            }
            if mode_sel != cur_mode {
                actions.push(Action::SetMode(mode_sel.clone()));
            }
            ui.weak(match cur_mode.as_str() {
                "toggle" => t(k::UI_HINT_TOGGLE_PRESS),
                "macro" => t(k::UI_HINT_MACRO_MODE),
                "hold" => t(k::UI_HINT_HOLD_ROUTE),
                _ => t(k::UI_HINT_TAP),
            });
                });
                ui.end_row();

                if mode_sel == "hold" {
                    edit_label(ui, &t(k::UI_LBL_HOLD_REPEAT), label_w);
                    ui.horizontal(|ui| {
                let cur = self
                    .cfg
                    .get("commands")
                    .and_then(|v| v.get(cmd))
                    .and_then(|c| c.get("hold_repeat_ms"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as u32;
                let mut repeat = cur;
                egui::ComboBox::from_id_salt(format!("hold_repeat_{cmd}"))
                    .selected_text(if repeat == 0 {
                        t(k::UI_OPT_HOLD_REPEAT_OFF)
                    } else {
                        format!("{repeat} ms")
                    })
                    .width(110.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut repeat, 0, t(k::UI_OPT_HOLD_REPEAT_OFF));
                        for v in [80u32, 120, 200, 300] {
                            ui.selectable_value(&mut repeat, v, format!("{v} ms"));
                        }
                    });
                if repeat != cur {
                    actions.push(Action::SetHoldRepeat(repeat));
                }
                    });
                    ui.end_row();
                }

                edit_label(ui, &t(k::UI_LBL_KEY_MAPPING), label_w);
                ui.horizontal_wrapped(|ui| {
                    if cur_mode == "macro" {
                        ui.weak(t(k::UI_HINT_KEY_BY_MACRO));
                    } else {
                let armed = self.capture_key_for == Some(cmd.to_string());
                let mut edit = self.key_edit.clone();
                let mut do_capture = false;
                let resp = ui.add_enabled(
                    !armed,
                    egui::TextEdit::singleline(&mut edit)
                        .background_color(theme::FIELD_BG)
                                    .margin(egui::Margin::symmetric(8, 6))
                        .desired_width(150.0),
                );
                if resp.changed() {
                    self.key_edit = edit.clone();
                }
                if (resp.lost_focus() || ui.input(|i| i.key_pressed(egui::Key::Enter)))
                    && !self.key_edit.trim().is_empty()
                {
                    actions.push(Action::SaveKey(self.key_edit.trim().to_uppercase()));
                }
                if !armed
                    && ui
                        .button("⌨")
                        .on_hover_text(t(k::UI_BTN_CAPTURE_KEY))
                        .clicked()
                {
                    do_capture = true;
                }
                if do_capture {
                    actions.push(Action::CaptureKey);
                }
                if armed {
                    if widgets::secondary_button(ui, t(k::UI_BTN_CANCEL)).clicked() {
                        self.capture_key_for = None;
                        self.status = t(k::MSG_KEY_CAPTURE_CANCELLED);
                    }
                } else if widgets::secondary_button(ui, t(k::UI_BTN_CLEAR_KEY)).clicked() {
                    actions.push(Action::ClearKey);
                }
                // Visible hint while capturing (ESC to cancel is the expectation; the exit is the "Cancel" button at the left of this row)
                if armed {
                    ui.colored_label(theme::WARNING, t(k::UI_HINT_PRESS_KEY));
                }
                if widgets::secondary_button(ui, t(k::UI_BTN_OSK)).clicked() {
                    // Opens the on-screen keyboard and enters capture mode: osk presses travel through the capture path, which records the full chord
                    // (SHIFT+A etc.); typing straight into the field would lose the modifiers (only the uppercase character remains).
                    actions.push(Action::LaunchOsk(cmd.to_string()));
                }
                let mod_cur = if self.key_mod_sel.is_empty() {
                    t(k::UI_LBL_MODIFIER)
                } else {
                    self.key_mod_sel.clone()
                };
                egui::ComboBox::from_id_salt(format!("key_mod_{cmd}"))
                    .selected_text(mod_cur)
                    .width(90.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.key_mod_sel, "CTRL".to_string(), "Ctrl");
                        ui.selectable_value(&mut self.key_mod_sel, "SHIFT".to_string(), "Shift");
                        ui.selectable_value(&mut self.key_mod_sel, "ALT".to_string(), "Alt");
                    });
                if !self.key_mod_sel.is_empty() {
                    let picked = self.key_mod_sel.clone();
                    self.key_mod_sel.clear();
                    actions.push(Action::SetModKey(picked));
                }
                    }
                    self.mutex_button_ui(ui, cmd);
                });
                ui.end_row();
                    });
            });
        });
        ui.add_space(16.0);
        let loading = self.capture_job != CaptureJob::None;
        let busy = self.proto_busy();
        // -- Recording actions; Save/Back sit at the right edge of this row --
        ui.horizontal(|ui| {
            if self.rec_mic.is_some() {
                if widgets::secondary_button(ui, t(k::UI_BTN_STOP_RECORDING)).clicked() {
                    actions.push(Action::StopRec);
                }
            } else if widgets::primary_button(ui, t(k::UI_BTN_RECORD)).clicked() {
                actions.push(Action::StartRec);
            }
            let resp =
                widgets::secondary_button_enabled(ui, t(k::UI_BTN_REBUILD_TEMPLATE), !busy && !loading);
            if resp.clicked() {
                actions.push(Action::GenProtoSingle);
            }
            if widgets::secondary_button(ui, t(k::UI_BTN_RENAME_CMD)).clicked() {
                self.rename_buf = phrase.clone();
                self.rename = Some(Rename::CommandPhrase(cmd.to_string()));
            }
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(t(k::UI_LBL_RECORDINGS))
                    .size(12.0)
                    .color(theme::MUTED),
            );
            super::pages::count_badge(ui, self.rec_list.len());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if widgets::primary_button_sized(ui, t(k::UI_BTN_SAVE), 76.0, 32.0, true).clicked()
                {
                    actions.push(Action::SaveAll);
                }
                if widgets::secondary_button_sized(ui, t(k::UI_BTN_BACK), 76.0, 32.0, true)
                    .clicked()
                {
                    actions.push(Action::Leave);
                }
            });
        });
        // -- Recording list (inline under the basic settings; bounded so the page keeps scrolling) --
        ui.add_space(6.0);
        let list_h = ((self.rec_list.len() as f32 + 1.0) * 34.0).clamp(68.0, 320.0);
        let rh = 34.0;
        if let Some((col, desc)) = self.rec_sort {
            sort_rec_rows(&mut self.rec_list, col, desc);
        }
        ui.scope(|ui| {
            ui.style_mut().visuals.widgets.noninteractive.bg_stroke = egui::Stroke::NONE;
            egui_extras::TableBuilder::new(ui)
                .id_salt("rec_table")
                .striped(true)
                .resizable(true)
                .min_scrolled_height(60.0)
                .max_scroll_height(list_h)
                .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                // File / origin / duration / time / actions (the last column takes the remaining width)
                .column(
                    egui_extras::Column::initial(160.0)
                        .at_least(70.0)
                        .clip(true),
                )
                .column(egui_extras::Column::initial(52.0).at_least(40.0))
                .column(egui_extras::Column::initial(52.0).at_least(40.0))
                .column(
                    egui_extras::Column::initial(140.0)
                        .at_least(70.0)
                        .clip(true),
                )
                .column(egui_extras::Column::remainder().at_least(104.0))
                .header(rh, |mut header| {
                    let cols = [
                        (t(k::UI_TBL_FILE), RecCol::File),
                        (t(k::UI_TBL_SOURCE), RecCol::Source),
                        (t(k::UI_TBL_LENGTH), RecCol::Length),
                        (t(k::UI_TBL_TIME), RecCol::Time),
                    ];
                    for (label, col) in cols {
                        header.col(|ui| {
                            sort_header(ui, &label, col, &mut self.rec_sort);
                        });
                    }
                    header.col(|ui| {
                        ui.weak(t(k::UI_TBL_ACTIONS));
                    });
                })
                .body(|mut body| {
                    for r in &self.rec_list {
                        body.row(rh, |mut row| {
                            row.col(|ui| {
                                // The longest part of a file name is the trailing timestamp; after truncation, hovering shows the full name
                                ui.add(
                                    egui::Label::new(egui::RichText::new(&r.file).monospace())
                                        .truncate(),
                                )
                                .on_hover_text(&r.file);
                            });
                            row.col(|ui| {
                                ui.add(
                                    egui::Label::new(match r.kind {
                                        crate::recordings::RecKind::Active => t(k::UI_OPT_ENROLLED),
                                        crate::recordings::RecKind::Learned => t(k::UI_OPT_LEARNED),
                                    })
                                    .truncate(),
                                );
                            });
                            row.col(|ui| {
                                ui.add(egui::Label::new(format!("{:.1}s", r.dur_s)).truncate());
                            });
                            row.col(|ui| {
                                ui.add(egui::Label::new(&r.ts).truncate());
                            });
                            row.col(|ui| {
                                if widgets::secondary_button(ui, t(k::UI_BTN_PLAY)).clicked() {
                                    actions.push(Action::Play(r.file.clone()));
                                }
                                // Double-click delete -- the first click turns red ("confirm delete"), the second executes
                                let armed_rec = self.armed_is(&ArmedDelete::Rec {
                                    cmd: cmd.to_string(),
                                    file: r.file.clone(),
                                });
                                let label = if armed_rec {
                                    t(k::UI_BTN_CONFIRM_DELETE)
                                } else {
                                    t(k::UI_BTN_DELETE)
                                };
                                let del_btn = widgets::destructive_button(ui, &label);
                                if del_btn.clicked() {
                                    actions.push(Action::DelRec(r.file.clone()));
                                }
                            });
                        });
                    }
                });
        });
        if save_name {
            let name = self.add_phrase.trim().to_string();
            self.set_cmd_field(cmd, "phrase", serde_json::Value::String(name.clone()));
            self.persist_cfg();
            self.status = crate::tfmt!(k::MSG_CMD_NAMED, name);
        }

        let mut save_all = false;
        let mut leave = false;
        for a in actions {
            match a {
                Action::Play(file) => self.play_rec(&file),
                Action::DelRec(file) => {
                    // Double-click delete -- the first click arms it, the second executes (the last recording goes through the same path)
                    let kind = ArmedDelete::Rec {
                        cmd: cmd.to_string(),
                        file: file.clone(),
                    };
                    if self.armed_is(&kind) {
                        self.armed_delete = None;
                        match crate::recordings::remove(&self.model_dir, &file) {
                            Ok(_) => {
                                self.log(&crate::tfmt!(k::MSG_REC_DELETED_LOG, file));
                                self.status = crate::tfmt!(k::MSG_REC_DELETED, file);
                            }
                            Err(e) => self.status = crate::tfmt!(k::ERR_DELETE, e),
                        }
                        self.refresh_rec_counts();
                        self.refresh_rec_list(cmd);
                    } else {
                        self.armed_delete = Some((kind, std::time::Instant::now()));
                    }
                }
                Action::StartRec => self.start_rec(cmd),
                Action::StopRec => self.stop_rec(),
                Action::CaptureKey => {
                    self.capture_key_for = Some(cmd.to_string());
                }
                Action::SaveKey(key) => {
                    self.set_cmd_field(cmd, "key", serde_json::Value::String(key.clone()));
                    self.key_edit = key.clone();
                    self.persist_cfg();
                    self.status = format!("{cmd} → {key}");
                }
                Action::SetModKey(m) => {
                    let cur = self.key_edit.trim().to_uppercase();
                    let merged = if cur.is_empty() {
                        m.clone()
                    } else {
                        format!("{m}+{cur}")
                    };
                    self.key_edit = merged.clone();
                    self.key_mod_sel.clear();
                    self.set_cmd_field(cmd, "key", serde_json::Value::String(merged.clone()));
                    self.persist_cfg();
                    self.status = format!("{cmd} → {merged}");
                }
                Action::ClearKey => {
                    self.key_edit.clear();
                    self.set_cmd_field(cmd, "key", serde_json::Value::String(String::new()));
                    self.persist_cfg();
                    self.status = format!("key of {cmd} cleared");
                }
                Action::SetMode(m) => {
                    self.set_cmd_field(cmd, "mode", serde_json::Value::String(m.clone()));
                    self.persist_cfg();
                    self.status =
                        crate::lang::tf(k::MSG_TRIGGER_MODE_SET, &[("{mode}", &mode_label(&m))]);
                    let line = self.status.clone();
                    self.log(&line);
                }
                Action::SetHoldRepeat(ms) => {
                    self.set_cmd_field(cmd, "hold_repeat_ms", serde_json::json!(ms));
                    self.persist_cfg();
                    self.status = format!("hold repeat: {ms} ms");
                }
                Action::SetTapHold(ms) => {
                    self.set_cmd_field(cmd, "tap_hold_ms", serde_json::json!(ms));
                    self.persist_cfg();
                    self.status = crate::lang::tf(
                        k::MSG_TAP_HOLD_SET,
                        &[("{ms}", &ms.to_string())],
                    );
                }
                Action::GenProtoSingle => self.start_proto_single(cmd),
                Action::LaunchOsk(target) => self.launch_osk(Some(&target)),
                Action::SaveAll => save_all = true,
                Action::Leave => leave = true,
            }
        }
        if save_all && !self.flush_pron_edit(cmd) {
            self.status = if self.ctx.is_some() {
                t(k::MSG_SAVED_LIVE)
            } else {
                t(k::MSG_SAVED_NEXT_START)
            };
        }
        if leave {
            self.leave_edit_page();
        }
    }

    pub(super) fn macro_save_from_edit(&mut self, cmd: &str) {
        let actions_v: Vec<crate::config::MacroAction> = self
            .macro_edit
            .iter()
            .filter_map(macro_row_to_action)
            .collect();
        let total_ms: u64 = actions_v.iter().map(crate::config::macro_action_ms).sum();
        if actions_v.len() > crate::config::MACRO_MAX_ACTIONS
            || total_ms > crate::config::MACRO_MAX_TOTAL_MS
        {
            self.status = t(k::ERR_MACRO_OVER_LIMIT_DETAIL);
            return;
        }
        use crate::config::MacroAction;
        let arr: Vec<serde_json::Value> = actions_v
            .iter()
            .map(|a| match a {
                MacroAction::Down(k) => serde_json::json!({"action": "down", "key": k}),
                MacroAction::Up(k) => serde_json::json!({"action": "up", "key": k}),
                MacroAction::Press(k) => serde_json::json!({"action": "press", "key": k}),
                MacroAction::Wait(ms) => serde_json::json!({"action": "wait", "ms": ms}),
            })
            .collect();
        self.set_cmd_field(cmd, "macro", serde_json::Value::Array(arr));
        self.persist_cfg();
        self.status = crate::lang::tf(k::MSG_MACRO_SAVED, &[("{n}", &actions_v.len().to_string())]);
        let line = self.status.clone();
        self.log(&line);
    }

    pub(super) fn macro_edit_page(&mut self, ui: &mut egui::Ui) {
        let Some(cmd) = self.macro_editor_open.clone() else {
            return;
        };
        // The command was deleted (not found in cfg) -> close the editor automatically (no editing or saving a ghost command)
        if self.cfg.get("commands").and_then(|v| v.get(&cmd)).is_none() {
            self.macro_editor_open = None;
            self.macro_edit_for = None;
            return;
        }
        // Macro buffer sync: reload from cfg on first open and when switching to another command
        if self.macro_edit_for.as_deref() != Some(cmd.as_str()) {
            self.macro_edit_for = Some(cmd.clone());
            self.macro_edit = macro_rows_from_cfg(&self.cfg, &cmd);
            self.macro_import_open = false;
            self.macro_import_errs.clear();
        }
        let phrase = self
            .cfg
            .get("commands")
            .and_then(|v| v.get(&cmd))
            .and_then(|c| c.get("phrase"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&cmd)
            .to_string();
        let ctx = ui.ctx().clone();
        let right_click_back = !self.macro_import_open
            && ui.input(|i| {
                i.pointer.secondary_clicked()
                    && i.pointer
                        .interact_pos()
                        .is_some_and(|p| ui.max_rect().contains(p))
            });
        let mut do_save = false;
        let mut do_close = false;
        ui.label(
            egui::RichText::new(crate::tfmt!(k::UI_TTL_MACRO_EDITOR_CMD, phrase))
                .size(18.0)
                .strong()
                .color(theme::TEXT),
        );
        ui.add_space(10.0);
                let mut rows = std::mem::take(&mut self.macro_edit);
                let est_ms: u64 = rows
                    .iter()
                    .map(|r| match r.kind {
                        MK_WAIT => r.param.trim().parse::<u64>().unwrap_or(0),
                        MK_PRESS => crate::config::MACRO_PRESS_MS as u64,
                        _ => 0,
                    })
                    .sum();
                let over_count = rows.len() > crate::config::MACRO_MAX_ACTIONS;
                let over_time = est_ms > crate::config::MACRO_MAX_TOTAL_MS;
                ui.horizontal(|ui| {
                    ui.label(t(k::UI_LBL_MACRO_ACTIONS));
                    let summary = crate::lang::tf(
                        k::MSG_MACRO_SUMMARY,
                        &[
                            ("{n}", &rows.len().to_string()),
                            ("{sec}", &format!("{:.1}", est_ms as f32 / 1000.0)),
                        ],
                    );
                    if over_time || over_count {
                        ui.colored_label(
                            theme::DANGER,
                            egui::RichText::new(format!(
                                "{summary} {}",
                                t(k::ERR_MACRO_OVER_LIMIT)
                            )),
                        );
                    } else {
                        ui.weak(summary);
                    }
                });
                // Row cards: type dropdown + argument field + up/down + remove; clicks are collected first and applied by row index
                // in descending order outside the row loop (so multiple operations in one frame do not invalidate indices -- same technique as the original actions block)
                let mut row_ops: Vec<(usize, Option<isize>)> = Vec::new(); // (row index, Some(±1) = move / None = delete)
                let mut add_clicked = false;
                let mut drag_insert: Option<usize> = None;
                let mut drag_move: Option<(usize, usize)> = None; // (from, insert position)
                let dragging = egui::DragAndDrop::has_payload_of_type::<usize>(ui.ctx());
                ui.horizontal(|ui| {
                    if widgets::secondary_button(ui, t(k::UI_BTN_ADD_ACTION)).clicked() {
                        add_clicked = true;
                    }
                    if widgets::secondary_button(ui, t(k::UI_BTN_TEXT_EDIT)).clicked() {
                        // Pre-fill the current sequence: entering this mode means "edit these actions as text"
                        self.macro_import_buf = macro_rows_to_text(&rows);
                        self.macro_import_errs.clear();
                        self.macro_import_open = true;
                    }
                    if !rows.is_empty() && rows.iter().any(|r| !macro_row_valid(r)) {
                        ui.colored_label(theme::DANGER, t(k::ERR_MACRO_ROW_INVALID));
                    }
                    // Save macro: invalid lines or over-limit greys out and writes nothing to disk
                    let can_save = !rows.is_empty()
                        && !over_count
                        && !over_time
                        && rows.iter().all(macro_row_valid);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if widgets::primary_button_enabled(
                            ui,
                            &t(k::UI_BTN_SAVE_MACRO),
                            can_save,
                        )
                        .clicked()
                        {
                            do_save = true;
                        }
                        if widgets::secondary_button_sized(
                            ui,
                            t(k::UI_BTN_BACK),
                            76.0,
                            32.0,
                            true,
                        )
                        .clicked()
                        {
                            do_close = true;
                        }
                    });
                });
                ui.add_space(6.0);
                // The list fills the page; ~44pt are reserved for the re-entry row below.
                // (This page has a stable height, so `available_height` no longer feeds a
                // window auto-size loop -- that is what made the old popup creep larger.)
                let rows_h = (ui.available_height() - 44.0).max(120.0);
                let mut row_bounds: Vec<egui::Rect> = Vec::new();
                egui::ScrollArea::vertical()
                    .id_salt("macro_rows_scroll")
                    .max_height(rows_h)
                    .auto_shrink([false, false])
                    // Disable stick_to_bottom while dragging: otherwise it keeps pulling the list and fights the drag near the bottom
                    .stick_to_bottom(!dragging)
                    .show(ui, |ui| {
                        let scroll_rect = ui.clip_rect();
                        for i in 0..rows.len() {
                            let row_resp = ui
                                .horizontal(|ui| {
                                    // Drag handle: the **only** control in this row that senses drag.
                                    // `dnd_set_drag_payload` writes the global payload once the drag actually starts,
                                    // using payload type usize so it stays distinguishable from other DnD uses.
                                    ui.add(egui::Label::new("⠿").sense(egui::Sense::drag()))
                                        .on_hover_cursor(egui::CursorIcon::Grab)
                                        .dnd_set_drag_payload(i);
                                    // Action type dropdown (down / up / press / wait)
                                    let kind_names = [
                                        t(k::UI_OPT_MACRO_DOWN),
                                        t(k::UI_OPT_MACRO_UP),
                                        t(k::UI_OPT_MACRO_CLICK),
                                        t(k::UI_OPT_MACRO_WAIT),
                                    ];
                                    egui::ComboBox::from_id_salt(format!("macro_kind_{i}"))
                                        .selected_text(kind_names[rows[i].kind].clone())
                                        .width(64.0)
                                        .show_ui(ui, |ui| {
                                            for (k, name) in kind_names.iter().enumerate() {
                                                ui.selectable_value(
                                                    &mut rows[i].kind,
                                                    k,
                                                    name.clone(),
                                                );
                                            }
                                        });
                                    // Argument field (key name / milliseconds); invalid rows get a red border (without an extra text marker)
                                    let param_hint = if rows[i].kind == MK_WAIT {
                                        t(k::UI_HINT_MACRO_WAIT_MS)
                                    } else {
                                        t(k::UI_HINT_MACRO_KEY)
                                    };
                                    let mut param = rows[i].param.clone();
                                    let invalid = !macro_row_valid(&rows[i]);
                                    ui.scope(|ui| {
                                        if invalid {
                                            // Colour the field's own border red instead of
                                            // drawing a second ring inside it.
                                            let stroke =
                                                egui::Stroke::new(1.0, theme::DANGER);
                                            let visuals = ui.visuals_mut();
                                            visuals.selection.stroke = stroke;
                                            for w in [
                                                &mut visuals.widgets.noninteractive,
                                                &mut visuals.widgets.inactive,
                                                &mut visuals.widgets.hovered,
                                                &mut visuals.widgets.active,
                                                &mut visuals.widgets.open,
                                            ] {
                                                w.bg_stroke = stroke;
                                            }
                                        }
                                        let _ = ui.add(
                                            egui::TextEdit::singleline(&mut param)
                                                .hint_text(param_hint)
                                                .background_color(theme::FIELD_BG)
                                                .margin(egui::Margin::symmetric(8, 6))
                                                .desired_width(120.0),
                                        );
                                    });
                                    rows[i].param = param;
                                    let cap_target = format!("__macro_{i}__");
                                    let capturing_this = self.capture_key_for.as_deref()
                                        == Some(cap_target.as_str());
                                    if rows[i].kind == MK_WAIT {
                                        ui.add_enabled(false, egui::Button::new("⌨"));
                                    } else if capturing_this {
                                        if ui.small_button(t(k::UI_BTN_CANCEL)).clicked() {
                                            self.capture_key_for = None;
                                        }
                                        ui.spinner();
                                    } else if ui.small_button("⌨").clicked() {
                                        self.capture_key_for = Some(cap_target);
                                    }
                                    // Up/down move + remove (edit the buffer directly; collect then apply)
                                    ui.add_enabled_ui(i > 0, |ui| {
                                        if ui.small_button(t(k::UI_BTN_MOVE_UP)).clicked() {
                                            row_ops.push((i, Some(-1)));
                                        }
                                    });
                                    ui.add_enabled_ui(i + 1 < rows.len(), |ui| {
                                        if ui.small_button(t(k::UI_BTN_MOVE_DOWN)).clicked() {
                                            row_ops.push((i, Some(1)));
                                        }
                                    });
                                    if ui.small_button(t(k::UI_BTN_REMOVE_ROW)).clicked() {
                                        row_ops.push((i, None));
                                    }
                                })
                                .response;
                            row_bounds.push(row_resp.rect);
                            // Drop detection is **pure geometry**, not `contains_pointer`, because child controls such as dropdowns and text fields
                            // would sit on top and make it miss (the official dnd_drop_zone uses contains_pointer, but there the drop area is empty).
                            //
                            if dragging {
                                if let Some(p) = ui.ctx().pointer_interact_pos() {
                                    if row_resp.rect.contains(p) {
                                        drag_insert = Some(if p.y < row_resp.rect.center().y {
                                            i
                                        } else {
                                            i + 1
                                        });
                                    }
                                }
                            }
                        }
                        if dragging {
                            // Blank area past the end of the list -> insert at the end
                            if let Some(p) = ui.ctx().pointer_interact_pos() {
                                let last = row_bounds
                                    .last()
                                    .map(|r| r.bottom())
                                    .unwrap_or(scroll_rect.top());
                                if scroll_rect.contains(p) && p.y > last {
                                    drag_insert = Some(rows.len());
                                }
                            }
                            // Insertion line (a 2px marker between rows): more intuitive than swapping with the hovered row, and it does not
                            // jitter back and forth on long lists
                            if let Some(k) = drag_insert {
                                let y = row_bounds.get(k).map(|r| r.top()).unwrap_or_else(|| {
                                    row_bounds
                                        .last()
                                        .map(|r| r.bottom())
                                        .unwrap_or(scroll_rect.top())
                                });
                                ui.painter().hline(
                                    scroll_rect.x_range(),
                                    y,
                                    egui::Stroke::new(2.0, ui.visuals().selection.bg_fill),
                                );
                            }
                            // Edge auto-scroll: egui has **no** built-in support (a crate-wide search for auto_scroll finds nothing),
                            // so the scroll amount is fed every frame from pointer proximity to the edge. Long macros (up to 64 actions) rely on it.
                            if let Some(p) = ui.ctx().pointer_interact_pos() {
                                if p.y < scroll_rect.top() + 22.0 {
                                    ui.scroll_with_delta(egui::vec2(0.0, 14.0));
                                } else if p.y > scroll_rect.bottom() - 22.0 {
                                    ui.scroll_with_delta(egui::vec2(0.0, -14.0));
                                }
                            }
                            // Release: take payload and drop point -> record one reorder (the buffer mutation happens outside the loop, see below)
                            if ui.input(|i| i.pointer.any_released()) {
                                if let (Some(from), Some(k)) = (
                                    egui::DragAndDrop::take_payload::<usize>(ui.ctx()),
                                    drag_insert,
                                ) {
                                    drag_move = Some((*from, k)); // take_payload returns the Arc; take the inner index
                                }
                            }
                        }
                    });
                // Row deletions and moves are applied in descending index order (multiple operations in one frame do not invalidate indices)
                row_ops.sort_by(|x, y| y.0.cmp(&x.0));
                for (i, op) in row_ops {
                    match op {
                        None => {
                            if i < rows.len() {
                                rows.remove(i);
                            }
                        }
                        Some(d) => {
                            let j = if d < 0 { i.saturating_sub(1) } else { i + 1 };
                            if j < rows.len() {
                                rows.swap(i, j);
                            }
                        }
                    }
                }
                // Drag reorder applied on the release frame.
                // **Never reorder during the drag** -- row control ids are index-based (`macro_kind_{i}`), so reordering mid-drag
                // would apply the in-progress drag state to a different row.
                if let Some((from, insert)) = drag_move {
                    reorder_rows(&mut rows, from, insert);
                }
                if add_clicked {
                    rows.push(MacroRow {
                        kind: 0,
                        param: String::new(),
                    });
                }
                self.macro_edit = rows;
                ui.horizontal(|ui| {
                    ui.label(t(k::UI_LBL_REENTRY));
                    let cur = self
                        .cfg
                        .get("commands")
                        .and_then(|v| v.get(&cmd))
                        .and_then(|c| c.get("macro_reentry"))
                        .and_then(|v| v.as_str())
                        .unwrap_or(crate::config::MACRO_REENTRY_IGNORE)
                        .to_string();
                    let mut sel = cur.clone();
                    egui::ComboBox::from_id_salt(format!("macro_reentry_{cmd}"))
                        .selected_text(reentry_label(&sel))
                        .width(110.0)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut sel,
                                "ignore".to_string(),
                                t(k::UI_OPT_REENTRY_IGNORE),
                            );
                            ui.selectable_value(
                                &mut sel,
                                "concurrent".to_string(),
                                t(k::UI_OPT_REENTRY_CONCURRENT),
                            );
                            ui.selectable_value(
                                &mut sel,
                                "interrupt".to_string(),
                                t(k::UI_OPT_REENTRY_INTERRUPT),
                            );
                        });
                    ui.weak(match sel.as_str() {
                        "concurrent" => t(k::UI_HINT_REENTRY_CONCURRENT),
                        "interrupt" => t(k::UI_HINT_REENTRY_INTERRUPT),
                        _ => t(k::UI_HINT_REENTRY_IGNORE),
                    });
                    if sel != cur {
                        self.set_cmd_field(
                            &cmd,
                            "macro_reentry",
                            serde_json::Value::String(sel.clone()),
                        );
                        self.persist_cfg();
                        self.status = crate::lang::tf(
                            k::MSG_REENTRY_SET,
                            &[("{mode}", &reentry_label(&sel))],
                        );
                        let line = self.status.clone();
                        self.log(&line);
                    }
                });
        // Save runs after the buffer is written back (macro_save_from_edit reads self.macro_edit)
        if do_save {
            self.macro_save_from_edit(&cmd);
        }
        // Back/right-click: the buffer stays in macro_edit and is reloaded via macro_edit_for on reopen.
        if do_close || right_click_back {
            self.macro_editor_open = None;
            self.macro_edit_for = None;
        }
        if self.macro_import_open {
            let mut buf = std::mem::take(&mut self.macro_import_buf);
            let buf_before = buf.clone();
            let errs = self.macro_import_errs.clone();
            let mut do_apply = false;
            let mut do_copy = false;
            let mut do_close_import = false;
            const TW: f32 = 420.0;
            let title = crate::tfmt!(k::UI_TTL_TEXT_EDIT, phrase);
            egui::Window::new(&title)
                .id(egui::Id::new("macro_text_win"))
                .title_bar(false)
                .collapsible(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .default_size(egui::vec2(TW, 300.0))
                .min_size(egui::vec2(TW, 240.0))
                .max_size(egui::vec2(TW, 700.0))
                .resizable([false, true])
                .show(&ctx, |w| {
                    w.label(
                        egui::RichText::new(&title)
                            .size(14.0)
                            .strong()
                            .color(theme::MUTED),
                    );
                    w.add_space(8.0);
                    w.label(
                        egui::RichText::new(t(k::UI_HINT_MACRO_TEXT_RULES))
                            .size(12.0)
                            .color(theme::MUTED),
                    );
                    let text_h = 200.0;
                    w.add_sized(
                        egui::vec2(w.available_width(), text_h),
                        egui::TextEdit::multiline(&mut buf)
                            .background_color(theme::FIELD_BG)
                            .margin(egui::Margin::symmetric(8, 6)),
                    );
                    if !errs.is_empty() {
                        w.colored_label(
                            theme::DANGER,
                            crate::lang::tf(
                                k::ERR_MACRO_LINES_INVALID,
                                &[("{n}", &errs.len().to_string())],
                            ),
                        );
                        for (ln, e) in &errs {
                            w.colored_label(
                                theme::DANGER,
                                crate::lang::tf(
                                    k::ERR_MACRO_LINE_DETAIL,
                                    &[
                                        ("{line}", &ln.to_string()),
                                        ("{reason}", &macro_line_err_text(e)),
                                    ],
                                ),
                            );
                        }
                    }
                    w.add_space(10.0);
                    w.with_layout(egui::Layout::right_to_left(egui::Align::Center), |w| {
                        if widgets::primary_button(w, t(k::UI_BTN_SAVE)).clicked() {
                            do_apply = true;
                        }
                        if widgets::secondary_button(w, t(k::UI_BTN_CANCEL)).clicked() {
                            do_close_import = true;
                        }
                        if widgets::secondary_button(w, t(k::UI_BTN_COPY_TEXT)).clicked() {
                            do_copy = true;
                        }
                    });
                });
            if buf != buf_before {
                self.macro_import_errs.clear();
            }
            self.macro_import_buf = buf;
            if do_close_import {
                self.macro_import_open = false;
                self.macro_import_errs.clear();
            }
            if do_copy {
                ctx.copy_text(self.macro_import_buf.clone());
                self.status = t(k::MSG_MACRO_COPIED);
                let line = self.status.clone();
                self.log(&line);
            }
            if do_apply {
                // "Save" = parse + replace the action list + write to disk (all in one step). With an invalid line,
                // apply returns false, the window stays open and reports per-line errors, and **nothing is written**.
                if self.apply_macro_import() {
                    self.macro_save_from_edit(&cmd);
                }
            }
        }
    }

    /// The actual execution of "import and replace" (a separate function: drawing only collects clicks, probes test the chain directly -- same pattern as exec_confirm).
    pub(super) fn apply_macro_import(&mut self) -> bool {
        use crate::config::MacroAction;
        let text = self.macro_import_buf.clone();
        let (ok, bad) = crate::config::parse_macro_text(&text);
        if !bad.is_empty() {
            self.macro_import_errs = bad;
            return false;
        }
        self.macro_edit = ok
            .iter()
            .map(|a| match a {
                MacroAction::Down(k) => MacroRow {
                    kind: 0,
                    param: k.clone(),
                },
                MacroAction::Up(k) => MacroRow {
                    kind: 1,
                    param: k.clone(),
                },
                MacroAction::Press(k) => MacroRow {
                    kind: MK_PRESS,
                    param: k.clone(),
                },
                MacroAction::Wait(ms) => MacroRow {
                    kind: MK_WAIT,
                    param: ms.to_string(),
                },
            })
            .collect();
        self.macro_import_open = false;
        self.macro_import_errs.clear();
        self.status = crate::lang::tf(k::MSG_MACRO_IMPORTED, &[("{ok}", &ok.len().to_string())]);
        let line = self.status.clone();
        self.log(&line);
        true
    }

    fn mutex_button_ui(&mut self, ui: &mut egui::Ui, cmd: &str) {
        if widgets::secondary_button(ui, t(k::UI_BTN_MUTEX)).clicked() && self.mutex_editor_open.as_deref() != Some(cmd)
        {
            self.mutex_editor_open = Some(cmd.to_string());
            self.mutex_edit_for = None; // Force the buffer to reload for this command
        }
        let n = self.mutex_set_of(cmd).len();
        if n > 0 {
            super::pages::count_badge(ui, n);
        }
    }

    pub(super) fn draw_mutex_editor(&mut self, ctx: &egui::Context) {
        let Some(cmd) = self.mutex_editor_open.clone() else {
            return;
        };
        // The command was deleted (not found in cfg) -> close the window automatically (same guard as the macro editor)
        if self.cfg.get("commands").and_then(|v| v.get(&cmd)).is_none() {
            self.mutex_editor_open = None;
            self.mutex_edit_for = None;
            return;
        }
        if self.mutex_edit_for.as_deref() != Some(cmd.as_str()) {
            self.mutex_edit_for = Some(cmd.clone());
            self.mutex_edit = self.mutex_set_of(&cmd);
        }
        let phrase = self
            .cfg
            .get("commands")
            .and_then(|v| v.get(&cmd))
            .and_then(|c| c.get("phrase"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&cmd)
            .to_string();
        // Candidate row snapshot (taken once before rendering, so the closure no longer borrows self.cfg)
        let mut rows: Vec<MutexRow> = Vec::new();
        // Entries of the top dropdown (**including itself**: it is a "current command" selector, not the candidate table)
        let mut all_cmds: Vec<(String, String)> = Vec::new();
        if let Some(cmds) = self.cfg.get("commands").and_then(|v| v.as_object()) {
            for (id, c) in cmds {
                let display = c
                    .get("phrase")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(id)
                    .to_string();
                all_cmds.push((id.clone(), display.clone()));
                if *id == cmd {
                    continue; // Exclude itself from the candidates (a mutex set never contains itself)
                }
                let mode = c
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("tap")
                    .to_string();
                let key = c
                    .get("key")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                rows.push(MutexRow {
                    id: id.clone(),
                    display,
                    mode,
                    key,
                });
            }
        }
        all_cmds.sort_by(|a, b| {
            a.1.to_lowercase()
                .cmp(&b.1.to_lowercase())
                .then_with(|| a.0.cmp(&b.0))
        });
        let checked: std::collections::BTreeSet<String> = self.mutex_edit.iter().cloned().collect();
        let (col, desc) = self.mutex_sort.unwrap_or((MutexCol::Name, false));
        sort_mutex_rows(&mut rows, &checked, self.mutex_pin_checked, col, desc);
        let mut do_save = false;
        let mut do_close = false;
        // The command selected in the top dropdown: only recorded this frame, switched after the window closes (switching writes to disk and reloads buffers)
        let mut switch_to: Option<String> = None;
        let title = crate::tfmt!(k::UI_TTL_MUTEX, phrase);
        egui::Window::new(&title)
            .id(egui::Id::new("mutex_win"))
            .title_bar(false)
            .collapsible(false)
            .movable(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .default_size(egui::vec2(520.0, 430.0))
            .min_width(520.0)
            .max_width(520.0)
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new(&title)
                        .size(14.0)
                        .strong()
                        .color(theme::MUTED),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.label(t(k::UI_LBL_CMD));
                    let mut sel = cmd.clone();
                    let cur_text = all_cmds
                        .iter()
                        .find(|(id, _)| *id == cmd)
                        .map(|(_, d)| d.clone())
                        .unwrap_or_else(|| cmd.clone());
                    egui::ComboBox::from_id_salt("mutex_cmd_select")
                        .selected_text(cur_text)
                        // ComboBox::width is the minimum of "total width − 2×padding"; compensate to an actual width of ~190
                        .width(190.0 + 2.0 * ui.spacing().button_padding.x)
                        .show_ui(ui, |ui| {
                            for (id, disp) in &all_cmds {
                                ui.selectable_value(&mut sel, id.clone(), disp);
                            }
                        });
                    if sel != cmd {
                        switch_to = Some(sel);
                    }
                    widgets::checkbox(ui, &mut self.mutex_pin_checked, &t(k::UI_CHK_PIN_CHECKED));
                });
                ui.label(t(k::UI_HINT_MUTEX));
                ui.add_space(8.0);
                if rows.is_empty() {
                    ui.weak(t(k::UI_HINT_NO_OTHER_CMDS));
                } else {
                    let list_h = 280.0;
                    let table_w = 440.0_f32.min(ui.available_width());
                    ui.horizontal(|ui| {
                        let pad = ((ui.available_width() - table_w) / 2.0).max(0.0);
                        ui.add_space(pad);
                        ui.vertical(|ui| {
                            ui.set_width(table_w);
                            ui.scope(|ui| {
                                ui.style_mut().visuals.widgets.noninteractive.bg_stroke =
                                    egui::Stroke::NONE;
                                egui_extras::TableBuilder::new(ui)
                                    .id_salt("mutex_table")
                                    .striped(true)
                                    .resizable(true)
                                    .min_scrolled_height(60.0)
                                    .max_scroll_height(list_h)
                                    .cell_layout(egui::Layout::left_to_right(
                                        egui::Align::Center,
                                    ))
                                    .column(egui_extras::Column::initial(40.0).at_least(36.0))
                                    .column(
                                        egui_extras::Column::remainder()
                                            .at_least(100.0)
                                            .clip(true),
                                    )
                                    .column(egui_extras::Column::initial(90.0).at_least(60.0))
                                    .column(
                                        egui_extras::Column::initial(110.0)
                                            .at_least(70.0)
                                            .clip(true),
                                    )
                                    .header(30.0, |mut header| {
                                        header.col(|ui| {
                                            ui.weak(t(k::UI_TBL_EXCLUSIVE));
                                        });
                                        header.col(|ui| {
                                            sort_header(
                                                ui,
                                                &t(k::UI_TBL_NAME),
                                                MutexCol::Name,
                                                &mut self.mutex_sort,
                                            );
                                        });
                                        header.col(|ui| {
                                            sort_header(
                                                ui,
                                                &t(k::UI_TBL_TRIGGER_MODE),
                                                MutexCol::Mode,
                                                &mut self.mutex_sort,
                                            );
                                        });
                                        header.col(|ui| {
                                            sort_header(
                                                ui,
                                                &t(k::UI_TBL_KEY_MAPPING),
                                                MutexCol::Key,
                                                &mut self.mutex_sort,
                                            );
                                        });
                                    })
                                    .body(|mut body| {
                                        for r in &rows {
                                            body.row(30.0, |mut row| {
                                                row.col(|ui| {
                                                    let mut on =
                                                        self.mutex_edit.iter().any(|x| x == &r.id);
                                                    if widgets::checkbox(ui, &mut on, "").changed() {
                                                        self.mutex_edit
                                                            .retain(|x| x != &r.id);
                                                        if on {
                                                            self.mutex_edit.push(r.id.clone());
                                                        }
                                                    }
                                                });
                                                row.col(|ui| {
                                                    ui.add(
                                                        egui::Label::new(&r.display).truncate(),
                                                    );
                                                });
                                                row.col(|ui| {
                                                    if r.mode == "macro" {
                                                        ui.weak(t(k::UI_OPT_MACRO));
                                                    } else {
                                                        ui.weak(mode_label(&r.mode));
                                                    }
                                                });
                                                row.col(|ui| {
                                                    if r.mode == "macro" || r.key.is_empty() {
                                                        ui.weak("—");
                                                    } else {
                                                        ui.monospace(&r.key);
                                                    }
                                                });
                                            });
                                        }
                                    });
                            });
                        });
                    });
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.weak(crate::lang::tf(
                        k::MSG_MUTEX_SELECTED,
                        &[("{n}", &self.mutex_edit.len().to_string())],
                    ));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if widgets::primary_button(ui, t(k::UI_BTN_SAVE_EXCLUSION)).clicked() {
                            do_save = true;
                        }
                        if widgets::secondary_button(ui, &t(k::UI_BTN_CLOSE)).clicked() {
                            do_close = true;
                        }
                    });
                });
            });
        if let Some(new_cmd) = switch_to {
            self.switch_mutex_editor_to(&new_cmd);
        } else if do_save {
            self.apply_mutex_edit(&cmd);
        }
        if do_close {
            if self.mutex_dirty(&cmd) {
                self.apply_mutex_edit(&cmd);
            }
            self.mutex_editor_open = None;
            self.mutex_edit_for = None;
        }
    }

    /// Actual execution of the confirmation dialogs (separate functions: draw_modals renders the shell, probes test the chain directly)
    pub(super) fn exec_confirm(&mut self, conf: Confirm) {
        match conf {
            Confirm::RegenAll { .. } => self.start_proto_full(),
            // "Optimise recognition": persists and prompts for a restart; it does not regenerate on the spot (both directions alike).
            // Either direction invalidates the templates (the cache version includes the switch) and a full rebuild happens at load time, at equal cost;
            // and this process's front end is locked by a OnceLock (udkws_v2::frame_mean_norm has no setter), so
            // recomputing now would inevitably use the old one and force another full pass after restart -- one wasted full encode.
            Confirm::BoostRecognition { enable } => {
                self.settings.frame_mean_norm = enable;
                self.persist_settings();
                self.status = t(k::MSG_BOOST_SWITCH_SAVED);
            }
            Confirm::NoiseModel { enable } => {
                self.settings.noise_model = enable;
                self.persist_settings();
                self.status = t(k::MSG_NOISE_MODEL_SAVED);
            }
        }
    }

    /// Destructive-action confirmation and rename dialogs (called every frame from update, single entry point)
    pub(super) fn draw_modals(&mut self, ctx: &egui::Context) {
        // -- Full status text (the bar only shows a short hint) --
        if self.status_detail_open {
            let status = self
                .status_alert
                .clone()
                .unwrap_or_else(|| self.status.clone());
            let title = t(k::UI_TTL_STATUS_DETAILS);
            let choice = dialog_shell(
                ctx,
                "status_detail_modal",
                &title,
                460.0,
                DialogFooter::Single(t(k::UI_BTN_CLOSE)),
                |ui| {
                    ui.label(egui::RichText::new(status).size(13.0).color(theme::TEXT));
                    false
                },
            );
            if choice == DialogChoice::Cancel {
                self.status_detail_open = false;
            }
        }

        // -- Confirmation dialog --
        if let Some(conf) = self.confirm.clone() {
            let (title, body) = match &conf {
                Confirm::RegenAll { cmds, recs } => (
                    t(k::UI_BTN_REBUILD_TEMPLATE),
                    crate::tfmt!(k::MSG_CONFIRM_REBUILD_ALL, cmds, recs),
                ),
                Confirm::BoostRecognition { .. } => (
                    t(k::UI_CHK_BOOST_RECOGNITION),
                    t(k::MSG_CONFIRM_BOOST_REGEN),
                ),
                Confirm::NoiseModel { .. } => {
                    (t(k::UI_CHK_NOISE_MODEL), t(k::MSG_CONFIRM_NOISE_MODEL))
                }
            };
            let choice = dialog_shell(
                ctx,
                "confirm_modal",
                &title,
                400.0,
                DialogFooter::ConfirmCancel {
                    confirm: t(k::UI_BTN_CONFIRM),
                    enabled: true,
                    cancel: t(k::UI_BTN_CANCEL),
                },
                |ui| {
                    ui.label(egui::RichText::new(body).size(13.0).color(theme::TEXT));
                    false
                },
            );
            match choice {
                DialogChoice::Confirm => {
                    self.exec_confirm(conf);
                    self.confirm = None;
                }
                DialogChoice::Cancel => self.confirm = None,
                DialogChoice::None => {}
            }
        }
        if self.group_new_open {
            let title = t(k::UI_BTN_NEW_GROUP);
            let mut enter = false;
            let choice = dialog_shell(
                ctx,
                "new_group_modal",
                &title,
                380.0,
                DialogFooter::ConfirmCancel {
                    confirm: t(k::UI_BTN_OK),
                    enabled: true,
                    cancel: t(k::UI_BTN_CANCEL),
                },
                |ui| {
                    ui.horizontal(|ui| {
                        ui.label(t(k::UI_LBL_GROUP_NAME));
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.new_group_name)
                                .desired_width(220.0)
                                .background_color(theme::FIELD_BG)
                                .margin(egui::Margin::symmetric(8, 6)),
                        );
                        if resp.lost_focus() && ctx.input(|i| i.key_pressed(egui::Key::Enter)) {
                            enter = true;
                        }
                    });
                    enter
                },
            );
            match choice {
                DialogChoice::Confirm => {
                    let name = self.new_group_name.trim().to_string();
                    if !name.is_empty() {
                        self.save_new_group(&name);
                    }
                    self.group_new_open = false;
                    self.new_group_name.clear();
                }
                DialogChoice::Cancel => {
                    self.group_new_open = false;
                    self.new_group_name.clear();
                }
                DialogChoice::None => {}
            }
        }
        // -- Rename dialog --
        if let Some(ren) = self.rename.clone() {
            let title = match &ren {
                Rename::Group(_) => t(k::UI_TTL_RENAME_GROUP),
                Rename::CommandPhrase(_) => t(k::UI_BTN_RENAME_CMD),
            };
            let mut enter = false;
            let choice = dialog_shell(
                ctx,
                "rename_modal",
                &title,
                380.0,
                DialogFooter::ConfirmCancel {
                    confirm: t(k::UI_BTN_OK),
                    enabled: true,
                    cancel: t(k::UI_BTN_CANCEL),
                },
                |ui| {
                    ui.horizontal(|ui| {
                        ui.label(t(k::UI_LBL_NEW_NAME));
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.rename_buf)
                                .desired_width(220.0)
                                .background_color(theme::FIELD_BG)
                                .margin(egui::Margin::symmetric(8, 6)),
                        );
                        if resp.lost_focus() && ctx.input(|i| i.key_pressed(egui::Key::Enter)) {
                            enter = true;
                        }
                    });
                    enter
                },
            );
            match choice {
                DialogChoice::Confirm => {
                    let new = self.rename_buf.trim().to_string();
                    match ren {
                        Rename::Group(old) => self.rename_group(&old, &new),
                        Rename::CommandPhrase(cmd) => {
                            if !new.is_empty() {
                                self.set_cmd_field(
                                    &cmd,
                                    "phrase",
                                    serde_json::Value::String(new.clone()),
                                );
                                self.persist_cfg();
                                self.status = crate::tfmt!(k::MSG_CMD_DISPLAY_RENAMED, cmd, new);
                                self.log(&crate::tfmt!(k::MSG_CMD_RENAME_LOG, cmd, new));
                            }
                        }
                    }
                    self.rename = None;
                }
                DialogChoice::Cancel => self.rename = None,
                DialogChoice::None => {}
            }
        }
        // -- Start-up fatal error box (v2-only: refusing to start when construction fails; the real reason is shown in the box) --
        if let Some(err) = self.fatal_error.clone() {
            let title = t(k::UI_TTL_STARTUP_FAILED);
            let choice = dialog_shell(
                ctx,
                "fatal_modal",
                &title,
                420.0,
                DialogFooter::Single(t(k::UI_BTN_GOT_IT)),
                |ui| {
                    ui.colored_label(theme::DANGER, egui::RichText::new(&err).size(13.0));
                    false
                },
            );
            if choice == DialogChoice::Cancel {
                self.fatal_error = None;
            }
        }
    }
}
