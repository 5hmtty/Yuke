//! Engine construction: template marker -> command set -> nucleus templates -> `NucleiState`.

use super::align::St8Accum;
use super::live::LiveNuclei;
use super::templates::CommandTemplate;
use super::{
    Encoder256, EngineParams, NucleiMode, NucleiParams, NucleiState, NucleiTemplates,
};
use anyhow::Context;
use std::collections::HashMap;

/// `embed_proto_v2.json`: which commands have a built template. The acoustic templates themselves live
/// in `nuclei_cache`; this file only records keys.
pub(super) type TemplateMarker = HashMap<String, HashMap<String, Vec<f32>>>;

/// Read the template marker. A missing file is not an error -- a fresh install has no commands yet, and
/// recognition starts once pronunciations are registered.
pub(super) fn read_marker(model_dir: &str) -> anyhow::Result<TemplateMarker> {
    let path = std::path::Path::new(model_dir).join("embed_proto_v2.json");
    if !path.exists() {
        eprintln!(
            "[engine] no pronunciation templates yet; recognition starts once pronunciations are registered"
        );
        return Ok(HashMap::new());
    }
    let content = crate::crypto::read_text_auto(&path).with_context(|| {
        format!(
            "failed to read embed_proto_v2.json: {} (run gen-embed-proto-v2 first)",
            path.display()
        )
    })?;
    serde_json::from_str(&content).with_context(|| "failed to parse embed_proto_v2.json")
}

/// Commands to run = marker keys ∩ enabled commands (`enabled` empty = all marker keys, name-sorted).
///
/// A non-empty enabled set with no overlap is a user-fixable configuration error (recordings never
/// classified per command, or templates never generated), so it is reported instead of silently
/// degrading to "no commands".
/// Upper bound on the expected nucleus count taken from the command's own phrase (commands.json
/// `phrase` field, syllables counted per character); a missing phrase yields 1, i.e. no merging --
/// the conservative direction.
fn phrase_syllable_upper(model_dir: &str, cmd: &str) -> usize {
    let p = std::path::Path::new(model_dir).join("commands.json");
    let n = std::fs::read_to_string(&p)
        .ok()
        .and_then(|txt| serde_json::from_str::<serde_json::Value>(&txt).ok())
        .and_then(|v| v.get("commands").and_then(|c| c.get(cmd)).cloned())
        .and_then(|c| c.get("phrase").and_then(|x| x.as_str()).map(String::from))
        .map(|s| {
            s.split_whitespace()
                .map(|w| w.chars().count())
                .sum::<usize>()
        })
        .unwrap_or(0);
    n.max(1)
}

pub(super) fn select_commands(
    marker: &TemplateMarker,
    enabled: &[String],
) -> anyhow::Result<Vec<String>> {
    let wanted: Vec<String> = if enabled.is_empty() {
        let mut all: Vec<String> = marker.keys().cloned().collect();
        all.sort();
        all
    } else {
        enabled.to_vec()
    };
    let cmds: Vec<String> = wanted
        .iter()
        .filter(|name| marker.contains_key(*name))
        .cloned()
        .collect();
    if cmds.is_empty() && marker.is_empty() {
        // v2-only first run with no commands: a missing template file or an empty object {} still
        // constructs a 0-command engine safely (gate and UI handle zero commands naturally);
        // registering pronunciations (gen_embed_proto*) applies on reload.
        return Ok(cmds);
    }
    if cmds.is_empty() {
        let mut have: Vec<String> = marker.keys().cloned().collect();
        have.sort();
        anyhow::bail!(
            "embed_proto_v2.json has no usable command template (none of the enabled commands {wanted:?} appears in the covered set {have:?};\
             usually the recordings are not classified per command or the templates were never generated -- regenerate that command's template on the Commands tab,\
             or run gen-embed-proto-v2 for a full rebuild)"
        );
    }
    Ok(cmds)
}

/// Nuclei state for `cmds`; `None` when there is nothing to recognise.
///
/// `enc.reset_state()` runs after the build attempt but before the error propagates: a failed build must
/// still leave the encoder clean for the (possible) retry, exactly as the inlined version did.
pub(super) fn build_nuclei_state(
    enc: &mut Encoder256,
    model_dir: &str,
    cmds: &[String],
    p: &EngineParams,
) -> anyhow::Result<Option<NucleiState>> {
    if cmds.is_empty() {
        return Ok(None);
    }
    let cr_dir = std::path::Path::new(model_dir).join("command_recordings");
    // Upper bound on the expected nucleus count taken from the phrase itself
    // (phrase_syllable_upper, missing -> 1 = no merging, the conservative direction).
    let phrase_cap: Vec<usize> = cmds
        .iter()
        .map(|c| phrase_syllable_upper(model_dir, c))
        .collect();
    // "Multi-nucleus" explicit override: None = derive from templates, Some(false) = force a single nucleus
    let multi_ov: Vec<Option<bool>> = cmds
        .iter()
        .map(|c| crate::config::multi_override(model_dir, c))
        .collect();
    let built = crate::nuclei_cache::load_or_build(enc, &cr_dir, cmds, model_dir, p.k, p.act_db);
    enc.reset_state();
    let loaded = built.with_context(|| {
        format!("failed to build the syllable-nucleus templates (model_dir={model_dir})")
    })?;
    let mut per_cmd = loaded.per_cmd;
    plan_templates(&mut per_cmd, &phrase_cap, &multi_ov);
    let state = NucleiState {
        p: NucleiParams::from_v2(p),
        templates: NucleiTemplates {
            per_cmd,
            char_dur_prior: loaded.prior,
        },
        st8: St8Accum::new(),
        single_durs: Vec::new(),
        refr_until_pf: 0,
        mode: NucleiMode::Live(LiveNuclei::new(cmds.len())),
    };
    eprintln!(
        "[engine] syllable-nucleus counting enabled: commands {:?} syllable-length prior {:.2}s (offline finish is a full pass; live is causal)",
        cmds, state.templates.char_dur_prior
    );
    Ok(Some(state))
}

/// Fast live speech can produce fewer nuclei than the recorded template.
/// Apply the phrase cap and explicit override to expected nuclei and sequence availability;
/// disabling multi-nuclei forces one nucleus so the first match can emit without waiting for burst close.
pub(super) fn plan_templates(
    per_cmd: &mut [CommandTemplate],
    phrase_cap: &[usize],
    multi_ov: &[Option<bool>],
) {
    for (i, t) in per_cmd.iter_mut().enumerate() {
        let from_templates = if t.exp_nuclei >= 2 && t.seq.is_some() {
            phrase_cap[i].max(t.exp_nuclei)
        } else if t.exp_nuclei >= 1 {
            t.exp_nuclei
        } else {
            phrase_cap[i].max(1)
        };
        t.exp_nuclei = crate::config::apply_multi_override(from_templates, multi_ov[i]);
        t.phrase_len = phrase_cap[i];
        t.force_single = multi_ov[i] == Some(false);
        if multi_ov[i] == Some(false) || phrase_cap[i] < 2 {
            t.seq = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::templates::CmdSeqTemplate;
    use super::*;

    fn marker(names: &[&str]) -> TemplateMarker {
        names
            .iter()
            .map(|n| (n.to_string(), HashMap::new()))
            .collect()
    }

    /// A template with `nuclei` expected nuclei and (optionally) a sequence template over `seq_n` nuclei.
    fn tpl(nuclei: usize, seq_n: Option<usize>) -> CommandTemplate {
        CommandTemplate {
            centroid: vec![0.0; 2],
            med_rows: 10.0,
            exp_nuclei: nuclei,
            seq: seq_n.map(|n| CmdSeqTemplate {
                recs: vec![vec![vec![0.0; 2]]],
                n,
            }),
            rows: vec![],
            phrase_len: 0,
            force_single: false,
        }
    }

    #[test]
    fn select_commands_intersects_with_the_enabled_set() {
        // No enabled set: everything the marker covers, name-sorted (deterministic command order).
        assert_eq!(
            select_commands(&marker(&["b", "a"]), &[]).unwrap(),
            ["a", "b"]
        );
        // Enabled set: marker ∩ enabled, keeping the caller's order.
        assert_eq!(
            select_commands(&marker(&["a", "b"]), &["b".to_string()]).unwrap(),
            ["b"]
        );
        // A marker that exists but shares nothing with the enabled set is an error, not a 0-command engine.
        let err = select_commands(&marker(&["a"]), &["z".to_string()]).unwrap_err();
        assert!(
            err.to_string().contains("no usable command template"),
            "unexpected error: {err}"
        );
        // No marker at all is a legitimate first run.
        assert!(
            select_commands(&TemplateMarker::new(), &["z".to_string()])
                .unwrap()
                .is_empty()
        );
    }

    /// The branches of `plan_templates`, one per line: what the engine promises the UI and the counters.
    #[test]
    fn plan_templates_derives_expected_nuclei_and_keeps_sequences() {
        // ((phrase cap, override, template nuclei, sequence nuclei), (expected nuclei, sequence kept))
        let cases = [
            ((2usize, None, 2usize, Some(2usize)), (2usize, true)), // sequence template is authoritative
            ((3, None, 2, Some(2)), (3, true)), // floored by the phrase syllable count
            ((2, None, 1, None), (1, false)),   // single-nucleus template
            ((3, None, 0, None), (3, false)),   // no nucleus counted -> phrase
            ((2, Some(false), 2, Some(2)), (1, false)), // user forced a single nucleus
            ((2, None, 2, None), (2, false)),   // multi-nucleus but no sequence built
            ((1, None, 2, Some(2)), (2, false)), // single-syllable phrase: sequence mode is never used
        ];
        for ((phrase, ov, built, seq_n), (want_exp, want_seq)) in cases {
            let mut per_cmd = [tpl(built, seq_n)];
            plan_templates(&mut per_cmd, &[phrase], &[ov]);
            assert_eq!(
                per_cmd[0].exp_nuclei, want_exp,
                "phrase={phrase} ov={ov:?} built={built} seq={seq_n:?}"
            );
            assert_eq!(
                per_cmd[0].seq.is_some(),
                want_seq,
                "phrase={phrase} ov={ov:?} built={built} seq={seq_n:?}"
            );
            assert_eq!(
                per_cmd[0].phrase_len, phrase,
                "phrase={phrase} ov={ov:?} built={built} seq={seq_n:?}"
            );
        }
    }

    /// Applying the policy twice must not change anything the first application decided (construction
    /// runs it once, but a hot reload path must stay idempotent).
    #[test]
    fn plan_templates_is_idempotent() {
        let mut per_cmd = [tpl(2, Some(2))];
        plan_templates(&mut per_cmd, &[3], &[None]);
        let once = (
            per_cmd[0].exp_nuclei,
            per_cmd[0].seq.is_some(),
            per_cmd[0].phrase_len,
        );
        plan_templates(&mut per_cmd, &[3], &[None]);
        assert_eq!(
            (
                per_cmd[0].exp_nuclei,
                per_cmd[0].seq.is_some(),
                per_cmd[0].phrase_len,
            ),
            once,
            "a second application must not build a sequence back or inflate the count"
        );
    }
}
