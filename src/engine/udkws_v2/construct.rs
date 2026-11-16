//! Engine construction: template marker -> command set -> nucleus templates -> `NucleiState`.
//!
//! Split out of `Engine::from_model_dir_with`, which was one 160-line function mixing file IO, encoder
//! loading, command selection, two template policies and state assembly.

use super::*;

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
    // "Multi-pronunciation" explicit override: None = derive from templates, Some(false) = force a single nucleus
    let multi_ov: Vec<Option<bool>> = cmds
        .iter()
        .map(|c| crate::config::multi_override(model_dir, c))
        .collect();
    let built = crate::nuclei_cache::load_or_build(enc, &cr_dir, cmds, model_dir, p.k, p.act_db);
    enc.reset_state();
    let (cents, prior, _med_rows, seqs, exps, _stats) = built.with_context(|| {
        format!("failed to build the syllable-nucleus templates (model_dir={model_dir})")
    })?;
    let plan = plan_templates(&phrase_cap, &multi_ov, &exps, seqs);
    let state = NucleiState {
        p: NucleiParams::from_v2(p),
        templates: NucleiTemplates {
            cents,
            char_dur_prior: prior,
            exp_nuclei: plan.exp_nuclei,
            seq_tmpl: plan.seq,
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

/// What the engine should expect of each command.
pub(super) struct TemplatePlan {
    pub exp_nuclei: Vec<usize>,
    pub seq: Vec<Option<CmdSeqTemplate>>,
}

/// Template policy, one function because both answers turn on the same question: is this command really
/// multi-nucleus?
///
/// * a sequence template with n >= 2 makes the median nucleus count per recording authoritative -- it is
///   closer to real segmentation than the phrase -- floored by the phrase syllable count;
/// * a single-nucleus template keeps its own count; a template with no nucleus falls back to the phrase;
/// * `multi_nuclei = false` forces one nucleus and drops the sequence template.
pub(super) fn plan_templates(
    phrase_cap: &[usize],
    multi_ov: &[Option<bool>],
    built: &[usize],
    seqs: Vec<CmdSeqTemplate>,
) -> TemplatePlan {
    let exp_nuclei: Vec<usize> = (0..built.len())
        .map(|i| {
            let from_templates = if built[i] >= 2 && !seqs[i].recs.is_empty() {
                phrase_cap[i].max(built[i])
            } else if built[i] >= 1 {
                built[i]
            } else {
                phrase_cap[i].max(1)
            };
            crate::config::apply_multi_override(from_templates, multi_ov[i])
        })
        .collect();
    let seq = seqs
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            (multi_ov[i] != Some(false) && phrase_cap[i] >= 2 && s.n >= 2 && !s.recs.is_empty())
                .then_some(s)
        })
        .collect();
    TemplatePlan { exp_nuclei, seq }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marker(names: &[&str]) -> TemplateMarker {
        names
            .iter()
            .map(|n| (n.to_string(), HashMap::new()))
            .collect()
    }

    fn seq(n: usize) -> CmdSeqTemplate {
        CmdSeqTemplate {
            recs: vec![vec![vec![0.0f32; 256]]],
            n,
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

    /// The four branches of `plan_templates`, one per line: what the engine promises the UI.
    #[test]
    fn plan_templates_derives_expected_nuclei_and_keeps_sequences() {
        // (phrase_cap, multi_ov, built nuclei, template n) -> (exp_nuclei, sequence kept)
        let cases = [
            ((2usize, None, 2usize, 2usize), (2usize, true)), // sequence template is authoritative
            ((3, None, 2, 2), (3, true)), // floored by the phrase syllable count
            ((2, None, 1, 1), (1, false)), // single-nucleus template
            ((3, None, 0, 0), (3, false)), // no nucleus counted -> phrase
            ((2, Some(false), 2, 2), (1, false)), // user forced a single nucleus
            ((1, None, 2, 2), (2, false)), // phrase says 1 syllable: no sequence template
        ];
        for ((phrase, ov, built, n), (want_exp, want_seq)) in cases {
            let plan = plan_templates(&[phrase], &[ov], &[built], vec![seq(n)]);
            assert_eq!(
                plan.exp_nuclei,
                [want_exp],
                "phrase={phrase} ov={ov:?} built={built} n={n}"
            );
            assert_eq!(
                plan.seq[0].is_some(),
                want_seq,
                "phrase={phrase} ov={ov:?} built={built} n={n}"
            );
        }
    }

    /// A command whose template has no recording rows: `recs` empty must not be treated as a sequence.
    #[test]
    fn plan_templates_ignores_an_empty_sequence() {
        let empty = CmdSeqTemplate {
            recs: Vec::new(),
            n: 2,
        };
        let plan = plan_templates(&[2], &[None], &[2], vec![empty]);
        assert_eq!(plan.exp_nuclei, [2], "falls back to the built count");
        assert!(plan.seq[0].is_none(), "no rows, no sequence template");
    }
}
