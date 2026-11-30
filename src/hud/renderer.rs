//! Software renderer for the key-state HUD (tiny-skia + fontdue).
//!
//! The window is tiny, so a CPU pixmap is cheaper and much simpler than a second
//! egui viewport or a WebView. Only key changes and the fade timer redraw.

use std::collections::HashMap;

use anyhow::{Context, Result};
use fontdue::{Font, FontSettings, Metrics};
use tiny_skia::{
    Color, FillRule, Paint, PathBuilder, Pixmap, PremultipliedColorU8, Stroke, Transform,
};

use crate::hud::state::KeySnapshot;

const FONT: &[u8] = include_bytes!("../../assets/fonts/Inter-Medium.ttf");
const LAST_LINGER_MS: u64 = 800;
const LAST_FADE_MS: u64 = 250;
const BASE_W: f32 = 360.0;
const BASE_H: f32 = 72.0;

/// Content scale: DPI scale times how much the frame has been resized from the
/// default 360x72 logical frame. Keycaps and text scale with the frame.
fn effective_scale(width: u32, height: u32, dpi_scale: f32) -> f32 {
    let dpi = dpi_scale.max(0.5);
    let rel_w = width as f32 / (BASE_W * dpi);
    let rel_h = height as f32 / (BASE_H * dpi);
    (dpi * rel_w.min(rel_h)).clamp(0.5, 4.0)
}

struct Glyph {
    metrics: Metrics,
    coverage: Vec<u8>,
}

pub(crate) struct HudRenderer {
    font: Font,
    font_size: f32,
    ascent: f32,
    descent: f32,
    glyphs: HashMap<char, Glyph>,
    pixmap: Pixmap,
    scale: f32,
}

impl HudRenderer {
    pub(crate) fn new(width: u32, height: u32, dpi_scale: f32) -> Result<Self> {
        let font = Font::from_bytes(FONT, FontSettings::default())
            .map_err(|e| anyhow::anyhow!("failed to parse the bundled Inter font: {e}"))?;
        let scale = effective_scale(width, height, dpi_scale);
        let font_size = (20.0 * scale).round().max(10.0);
        let (ascent, descent) = font
            .horizontal_line_metrics(font_size)
            .map(|l| (l.ascent, l.descent))
            .unwrap_or((font_size * 0.8, -font_size * 0.2));
        let pixmap = Pixmap::new(width.max(1), height.max(1))
            .context("failed to allocate the HUD pixmap")?;
        Ok(Self {
            font,
            font_size,
            ascent,
            descent,
            glyphs: HashMap::new(),
            pixmap,
            scale,
        })
    }

    pub(crate) fn resize(&mut self, width: u32, height: u32, dpi_scale: f32) -> Result<()> {
        let scale = effective_scale(width, height, dpi_scale);
        if self.pixmap.width() != width || self.pixmap.height() != height {
            self.pixmap = Pixmap::new(width.max(1), height.max(1))
                .context("failed to resize the HUD pixmap")?;
        }
        self.set_scale(scale);
        Ok(())
    }

    fn set_scale(&mut self, scale: f32) {
        if (scale - self.scale).abs() < 1e-4 {
            return;
        }
        self.scale = scale;
        self.font_size = (20.0 * scale).round().max(10.0);
        let (ascent, descent) = self
            .font
            .horizontal_line_metrics(self.font_size)
            .map(|l| (l.ascent, l.descent))
            .unwrap_or((self.font_size * 0.8, -self.font_size * 0.2));
        self.ascent = ascent;
        self.descent = descent;
        self.glyphs.clear();
    }

    pub(crate) fn render(&mut self, snap: &KeySnapshot, opacity: f32, edit: bool) -> &Pixmap {
        let w = self.pixmap.width() as f32;
        let h = self.pixmap.height() as f32;
        self.pixmap.fill(Color::TRANSPARENT);

        let mut held: Vec<String> = snap.held.iter().map(|k| display_key(&k.label)).collect();
        let mut overflow = 0usize;
        if held.len() > 4 {
            overflow = held.len() - 4;
            held.truncate(4);
        }
        if overflow > 0 {
            held.push(format!("+{overflow}"));
        }

        let last = snap.last.as_ref().and_then(|l| {
            if l.age_ms > LAST_LINGER_MS + LAST_FADE_MS {
                return None;
            }
            let label = display_chord(&l.label);
            // A held key is already visible in the "held" row; don't show it twice.
            if snap.held.iter().any(|k| display_key(&k.label) == label) {
                return None;
            }
            let alpha = if l.age_ms <= LAST_LINGER_MS {
                1.0
            } else {
                1.0 - (l.age_ms - LAST_LINGER_MS) as f32 / LAST_FADE_MS as f32
            };
            Some((label, alpha.clamp(0.0, 1.0)))
        });

        if held.is_empty() && last.is_none() && !edit {
            return &self.pixmap;
        }

        for label in held.iter().chain(last.as_ref().map(|(s, _)| s)) {
            for ch in label.chars() {
                self.ensure_glyph(ch);
            }
        }

        let pad_x = 10.0 * self.scale;
        let pad_y = 7.0 * self.scale;
        let gap = 8.0 * self.scale;
        let text_h = self.ascent - self.descent;
        let key_h = text_h + 2.0 * pad_y;

        let held_w: Vec<f32> = held.iter().map(|s| self.measure(s) + 2.0 * pad_x).collect();
        let last_w = last
            .as_ref()
            .map(|(s, _)| self.measure(s) + 2.0 * pad_x)
            .unwrap_or(0.0);

        let mut content_w =
            held_w.iter().sum::<f32>() + gap * held_w.len().saturating_sub(1) as f32;
        if last.is_some() {
            if !held.is_empty() {
                content_w += gap * 2.0;
            }
            content_w += last_w;
        }

        if edit {
            // The edit backdrop is the whole draggable frame and is never shown
            // in normal mode.
            fill_round_rect(
                &mut self.pixmap,
                0.0,
                0.0,
                w,
                h,
                10.0 * self.scale,
                Color::from_rgba8(
                    40,
                    42,
                    48,
                    ((opacity + 0.15).min(1.0) * 255.0).round() as u8,
                ),
            );
            stroke_round_rect(
                &mut self.pixmap,
                0.0,
                0.0,
                w,
                h,
                10.0 * self.scale,
                1.5,
                Color::from_rgba8(120, 170, 255, 190),
            );
        }

        // A shared pill groups the keycaps and also backs a single key.
        if !held.is_empty() || last.is_some() {
            let bg_pad = 9.0 * self.scale;
            let bg_w = (content_w + 2.0 * bg_pad).min(w);
            let bg_h = (key_h + 2.0 * bg_pad).min(h);
            let bg_x = (w - bg_w) / 2.0;
            let bg_y = (h - bg_h) / 2.0;
            fill_round_rect(
                &mut self.pixmap,
                bg_x,
                bg_y,
                bg_w,
                bg_h,
                10.0 * self.scale,
                Color::from_rgba8(16, 18, 22, (opacity * 255.0).round() as u8),
            );
            stroke_round_rect(
                &mut self.pixmap,
                bg_x,
                bg_y,
                bg_w,
                bg_h,
                10.0 * self.scale,
                1.0,
                Color::from_rgba8(255, 255, 255, (34.0 * opacity).round() as u8),
            );
            let (mut x, y) = (bg_x + bg_pad, bg_y + bg_pad);
            for (label, width) in held.iter().zip(held_w.iter()) {
                self.draw_keycap(x, y, *width, key_h, label, 1.0, false);
                x += *width + gap;
            }
            if let Some((label, alpha)) = last.as_ref() {
                if !held.is_empty() {
                    x += gap;
                }
                self.draw_keycap(x, y, last_w, key_h, label, *alpha, true);
            }
        }

        if edit {
            // Corner marks on the same frame drawn above.
            let s = 7.0 * self.scale;
            for (cx, cy) in [
                (1.0, 1.0),
                (w - s - 1.0, 1.0),
                (1.0, h - s - 1.0),
                (w - s - 1.0, h - s - 1.0),
            ] {
                fill_round_rect(
                    &mut self.pixmap,
                    cx,
                    cy,
                    s,
                    s,
                    2.0,
                    Color::from_rgba8(120, 170, 255, 220),
                );
            }
            if held.is_empty() && last.is_none() {
                let label = "HUD";
                for ch in label.chars() {
                    self.ensure_glyph(ch);
                }
                let tw = self.measure(label);
                let x = (w - tw) / 2.0;
                let baseline = (h - text_h) / 2.0 + self.ascent;
                self.draw_text(label, x, baseline, (235, 238, 245), 0.85);
            }
        }

        &self.pixmap
    }

    fn draw_keycap(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        label: &str,
        opacity: f32,
        accent: bool,
    ) {
        let radius = 6.0 * self.scale;
        let fill = if accent {
            Color::from_rgba8(32, 42, 64, (245.0 * opacity).round() as u8)
        } else {
            Color::from_rgba8(38, 40, 46, (245.0 * opacity).round() as u8)
        };
        fill_round_rect(&mut self.pixmap, x, y, w, h, radius, fill);
        let border = if accent {
            Color::from_rgba8(116, 164, 255, (210.0 * opacity).round() as u8)
        } else {
            Color::from_rgba8(255, 255, 255, (46.0 * opacity).round() as u8)
        };
        stroke_round_rect(&mut self.pixmap, x, y, w, h, radius, 1.0, border);

        let tw = self.measure(label);
        let tx = x + (w - tw) / 2.0;
        let text_h = self.ascent - self.descent;
        let baseline = y + (h - text_h) / 2.0 + self.ascent;
        let color = if accent {
            (235, 242, 255)
        } else {
            (238, 240, 245)
        };
        self.draw_text(label, tx, baseline, color, opacity);
    }

    fn draw_text(&mut self, text: &str, x: f32, baseline: f32, rgb: (u8, u8, u8), opacity: f32) {
        let mut pen = x;
        for ch in text.chars() {
            self.ensure_glyph(ch);
            if let Some(g) = self.glyphs.get(&ch) {
                let gx = (pen + g.metrics.xmin as f32).round() as i32;
                let gy =
                    (baseline - g.metrics.height as f32 - g.metrics.ymin as f32).round() as i32;
                composite_mask(
                    &mut self.pixmap,
                    &g.coverage,
                    g.metrics.width,
                    g.metrics.height,
                    gx,
                    gy,
                    rgb,
                    opacity,
                );
                pen += g.metrics.advance_width;
            }
        }
    }

    fn measure(&self, text: &str) -> f32 {
        text.chars()
            .map(|c| {
                self.glyphs
                    .get(&c)
                    .map(|g| g.metrics.advance_width)
                    .unwrap_or(0.0)
            })
            .sum()
    }

    fn ensure_glyph(&mut self, ch: char) {
        if !self.glyphs.contains_key(&ch) {
            let (metrics, coverage) = self.font.rasterize(ch, self.font_size);
            self.glyphs.insert(ch, Glyph { metrics, coverage });
        }
    }
}

/// Display label for a single key. Unknown names pass through.
pub(crate) fn display_key(label: &str) -> String {
    match label {
        "CTRL" => "Ctrl".into(),
        "SHIFT" => "Shift".into(),
        "ALT" => "Alt".into(),
        "WIN" => "Win".into(),
        "ENTER" => "Enter".into(),
        "SPACE" => "Space".into(),
        "ESC" | "ESCAPE" => "Esc".into(),
        "TAB" => "Tab".into(),
        "BACKSPACE" => "Backspace".into(),
        "DELETE" => "Del".into(),
        "INSERT" => "Ins".into(),
        "HOME" => "Home".into(),
        "END" => "End".into(),
        "PAGEUP" => "PgUp".into(),
        "PAGEDOWN" => "PgDn".into(),
        "UP" | "ARROWUP" => "↑".into(),
        "DOWN" | "ARROWDOWN" => "↓".into(),
        "LEFT" | "ARROWLEFT" => "←".into(),
        "RIGHT" | "ARROWRIGHT" => "→".into(),
        "LBUTTON" => "LMB".into(),
        "RBUTTON" => "RMB".into(),
        "MBUTTON" => "MMB".into(),
        "MOUSE4" => "M4".into(),
        "MOUSE5" => "M5".into(),
        _ if label.chars().count() == 1 => label.to_ascii_uppercase(),
        _ => label.to_string(),
    }
}

fn display_chord(label: &str) -> String {
    label
        .split('+')
        .map(|part| display_key(part.trim()))
        .collect::<Vec<_>>()
        .join("+")
}

fn round_rect_path(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<tiny_skia::Path> {
    let r = r.min(w / 2.0).min(h / 2.0);
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.quad_to(x + w, y, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.quad_to(x + w, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.quad_to(x, y + h, x, y + h - r);
    pb.line_to(x, y + r);
    pb.quad_to(x, y, x + r, y);
    pb.close();
    pb.finish()
}

fn fill_round_rect(pixmap: &mut Pixmap, x: f32, y: f32, w: f32, h: f32, r: f32, color: Color) {
    let Some(path) = round_rect_path(x, y, w, h, r) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    pixmap.fill_path(
        &path,
        &paint,
        FillRule::Winding,
        Transform::identity(),
        None,
    );
}

fn stroke_round_rect(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    width: f32,
    color: Color,
) {
    if width <= 0.0 {
        return;
    }
    let Some(path) = round_rect_path(x, y, w, h, r) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    let stroke = Stroke {
        width,
        ..Default::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

/// Composite a fontdue coverage mask onto a premultiplied RGBA pixmap.
fn composite_mask(
    pixmap: &mut Pixmap,
    coverage: &[u8],
    mask_w: usize,
    mask_h: usize,
    dst_x: i32,
    dst_y: i32,
    color: (u8, u8, u8),
    opacity: f32,
) {
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let pixels = pixmap.pixels_mut();
    let (tr, tg, tb) = (
        color.0 as f32 / 255.0,
        color.1 as f32 / 255.0,
        color.2 as f32 / 255.0,
    );

    for my in 0..mask_h as i32 {
        let py = dst_y + my;
        if py < 0 || py >= ph {
            continue;
        }
        for mx in 0..mask_w as i32 {
            let px = dst_x + mx;
            if px < 0 || px >= pw {
                continue;
            }
            let cov = coverage[my as usize * mask_w + mx as usize];
            if cov == 0 {
                continue;
            }
            let sa = (cov as f32 / 255.0) * opacity;
            if sa <= 0.0 {
                continue;
            }
            let sr = tr * sa;
            let sg = tg * sa;
            let sb = tb * sa;
            let idx = (py * pw + px) as usize;
            let d = pixels[idx];
            let inv = 1.0 - sa;
            let dr = d.red() as f32 / 255.0;
            let dg = d.green() as f32 / 255.0;
            let db = d.blue() as f32 / 255.0;
            let da = d.alpha() as f32 / 255.0;
            let out_a = (sa + da * inv).clamp(0.0, 1.0);
            let a = (out_a * 255.0).round() as u8;
            let to_u8 = |c: f32| ((c * 255.0).round().clamp(0.0, 255.0) as u8).min(a);
            let r = to_u8(sr + dr * inv);
            let g = to_u8(sg + dg * inv);
            let b = to_u8(sb + db * inv);
            if let Some(p) = PremultipliedColorU8::from_rgba(r, g, b, a) {
                pixels[idx] = p;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud::state::KeySnapshot;

    #[test]
    fn display_names_are_compact() {
        assert_eq!(display_key("CTRL"), "Ctrl");
        assert_eq!(display_key("SHIFT"), "Shift");
        assert_eq!(display_key("F8"), "F8");
        assert_eq!(display_chord("CTRL+E"), "Ctrl+E");
    }

    #[test]
    fn empty_snapshot_renders_transparent() {
        let mut r = HudRenderer::new(360, 72, 1.0).unwrap();
        let pix = r.render(&KeySnapshot::default(), 0.72, false);
        assert!(pix.pixels().iter().all(|p| p.alpha() == 0));
    }

    #[test]
    fn held_snapshot_draws_pixels() {
        let mut r = HudRenderer::new(360, 72, 1.0).unwrap();
        let snap = KeySnapshot {
            held: vec![crate::hud::state::HeldKey {
                label: "W".into(),
                age_ms: 10,
            }],
            last: None,
        };
        let pix = r.render(&snap, 0.72, false);
        assert!(pix.pixels().iter().any(|p| p.alpha() > 0));
    }
}
