//! Template marker I/O: `embed_proto_v2.json` and the per-command generation entry points.
//!
//! The marker file records **which commands have a template** (`{cmd:{}}`); the acoustic numbers live in
//! `nuclei_cache`. This module owns the file: classification of a recording's filename to a command id,
//! whole-directory regeneration (`gen_embed_proto`), single-command regeneration
//! (`gen_embed_proto_single`), and removal. The marker is a small JSON object, so updates parse and
//! re-serialize it instead of maintaining a fragile text scanner.
//!
//! Files are written through `write_json_atomic_v2` (encrypt -> temp -> rename), which the cache and
//! proto_meta also use.

use super::templates::{build_nuclei_templates, classify_recording};
use super::{Encoder256, EngineParams};
use anyhow::Context;
use std::collections::HashMap;

/// Candidate command ids for classification: every command id in the model directory's commands.json ∪ the existing
/// embed_proto_v2.json keys (neither has any -> empty set and classify_recording falls back to the first segment).
/// A full regeneration therefore self-heals: a corrected classification writes the right id back, and the old wrong key
/// (e.g. "new") disappears during the rewrite because it has no recordings of its own.
pub(super) fn load_candidate_cmd_ids(model_dir: &str) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    let cj = std::path::Path::new(model_dir).join("commands.json");
    if let Ok(t) = std::fs::read_to_string(&cj) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&t) {
            let obj = v.get("commands").and_then(|x| x.as_object());
            ids.extend(obj.into_iter().flat_map(|o| o.keys().cloned()));
        }
    }
    let pj = std::path::Path::new(model_dir).join("embed_proto_v2.json");
    // L1 dual-compatible read (plaintext/ciphertext magic detection; unreadable -> no keys, so classification falls back to commands.json)
    if let Ok(t) = crate::crypto::read_text_auto(&pj) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&t) {
            ids.extend(v.as_object().into_iter().flat_map(|o| o.keys().cloned()));
        }
    }
    ids.sort();
    ids.dedup();
    ids
}

pub fn gen_embed_proto(model_dir: &str, encoder: Option<&str>, gate: f64) -> anyhow::Result<()> {
    let mut enc = match encoder {
        Some(e) => Encoder256::load(std::path::Path::new(e))?,
        None => Encoder256::load_best(model_dir)?,
    };
    let cr_dir = std::path::Path::new(model_dir).join("command_recordings");
    let mut per_cmd: HashMap<String, usize> = HashMap::new();
    // Classification candidates = commands.json ∪ existing template keys (supports command ids containing '_', see classify_recording)
    let cand = load_candidate_cmd_ids(model_dir);
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&cr_dir)
        .with_context(|| format!("failed to read {}", cr_dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
        .collect();
    files.sort();
    for f in &files {
        let name = f.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let cmd = classify_recording(name, &cand);
        if !cmd.is_empty() {
            *per_cmd.entry(cmd).or_insert(0) += 1;
        }
    }
    // embed_proto_v2.json only records which commands have a template key; the acoustic templates come from nuclei_cache.
    let mut doc: HashMap<String, HashMap<String, Vec<f32>>> = HashMap::new();
    let mut cmd_names: Vec<&String> = per_cmd.keys().collect();
    cmd_names.sort();
    for cmd in cmd_names {
        doc.insert(cmd.clone(), HashMap::new());
        println!("  {cmd}: {} recordings", per_cmd[cmd]);
    }
    let out_path = std::path::Path::new(model_dir).join("embed_proto_v2.json");
    // L1: the same encrypted atomic write path as single-command updates
    write_json_atomic_v2(&out_path, &serde_json::to_string_pretty(&doc)?)?;
    // Record the input fingerprint of this template build; startup uses it to decide whether to rebuild automatically
    crate::engine::proto_meta::write_meta(model_dir, &cand);
    println!(
        "saved {} commands -> {} (encoder {})",
        doc.len(),
        out_path.display(),
        enc.src_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("?")
    );
    // At the end of the same flow: write or update the syllable-nucleus template cache (nuclei_templates_v2.json.enc) --
    // recording and encoder changes are regenerated here, and startup's from_model_dir hits the templates to avoid ~4.5 s of re-encoding.
    // Centroids and priors are computed in the same encoder session (the build resets state per recording);
    // a failure only logs a WARN and does not affect the embed_proto_v2.json result.
    let k = EngineParams::default().k;
    let cmds_all: Vec<String> = per_cmd.keys().cloned().collect();
    match build_nuclei_templates(&mut enc, &cr_dir, &cmds_all, gate) {
        Ok((templates, _prior)) => {
            crate::nuclei_cache::store_full(
                model_dir,
                &enc.src_md5,
                k,
                &cr_dir,
                &cmds_all,
                &templates,
            );
        }
        Err(e) => eprintln!(
            "[engine][WARN] syllable-nucleus template cache skipped (on-the-fly build failed): {e:#}"
        ),
    }
    Ok(())
}

/// Regenerate the v2 template for a single command (the UI's "regenerate pronunciation template" entry):
/// update that command's marker in embed_proto_v2.json and recompute the nuclei template cache;
/// other commands' entries are preserved.
pub fn gen_embed_proto_single(
    model_dir: &str,
    encoder: Option<&str>,
    command: &str,
    gate: f64,
) -> anyhow::Result<()> {
    anyhow::ensure!(!command.is_empty(), "empty command name");
    let mut enc = match encoder {
        Some(e) => Encoder256::load(std::path::Path::new(e))?,
        None => Encoder256::load_best(model_dir)?,
    };
    let cr_dir = std::path::Path::new(model_dir).join("command_recordings");
    let mut cand = load_candidate_cmd_ids(model_dir);
    if !cand.iter().any(|c| c == command) {
        cand.push(command.to_string());
        cand.sort();
    }
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&cr_dir)
        .with_context(|| {
            format!(
                "failed to read {} (record some takes first)",
                cr_dir.display()
            )
        })?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("wav")
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .map_or(false, |n| classify_recording(n, &cand) == command)
        })
        .collect();
    files.sort();
    anyhow::ensure!(
        !files.is_empty(),
        "command {command} has no recordings in command_recordings"
    );
    update_proto_entry(model_dir, command, "{}")
        .with_context(|| format!("failed to write the template marker for {command}"))?;
    crate::engine::proto_meta::update_command_meta(model_dir, command);
    println!(
        "  {command}: {} recordings -> template marker updated (other entries untouched)",
        files.len()
    );
    let k = EngineParams::default().k;
    {
        crate::nuclei_cache::store_single(model_dir, k, &cr_dir, &cand, command, &mut enc, gate);
    }
    Ok(())
}

/// Replace `command`'s entry with `entry_pretty` (an already serialized entry json) and write it back to
/// `embed_proto_v2.json` (atomic replacement). If the file exists, replace the entry; otherwise create
/// a document containing only that command.
fn update_proto_entry(model_dir: &str, command: &str, entry_pretty: &str) -> anyhow::Result<()> {
    let path = std::path::Path::new(model_dir).join("embed_proto_v2.json");
    // Plaintext and ciphertext are both accepted as the base document.
    let text = crate::crypto::read_text_auto(&path).ok();
    let new_text = splice_proto_entry_text(text.as_deref(), command, entry_pretty)?;
    write_json_atomic_v2(&path, &new_text)
}

pub fn remove_embed_proto_entry(model_dir: &str, command: &str) -> anyhow::Result<()> {
    let path = std::path::Path::new(model_dir).join("embed_proto_v2.json");
    let Ok(text) = crate::crypto::read_text_auto(&path) else {
        return Ok(());
    };
    let new_text = splice_remove_entry_text(&text, command)?;
    if new_text == text {
        return Ok(());
    }
    write_json_atomic_v2(&path, &new_text)
}

/// Remove one marker entry and return the normalized JSON document. A missing entry leaves the input unchanged.
fn splice_remove_entry_text(text: &str, command: &str) -> anyhow::Result<String> {
    validate_command_name(command)?;
    let mut doc = parse_marker(text)?;
    if doc.remove(command).is_none() {
        return Ok(text.to_string());
    }
    Ok(serde_json::to_string_pretty(&doc)?)
}

fn validate_command_name(command: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        !command.is_empty() && !command.contains('"') && !command.contains('\\'),
        "invalid character in the command name: {command:?}"
    );
    Ok(())
}

fn parse_marker(text: &str) -> anyhow::Result<serde_json::Map<String, serde_json::Value>> {
    let parsed: serde_json::Value = serde_json::from_str(text).map_err(|e| {
        anyhow::anyhow!("failed to parse the existing embed_proto_v2.json (run a full generation to repair it): {e}")
    })?;
    let Some(object) = parsed.as_object() else {
        anyhow::bail!("the top level of embed_proto_v2.json is not an object");
    };
    anyhow::ensure!(
        object.values().all(serde_json::Value::is_object),
        "embed_proto_v2.json marker values must be objects"
    );
    Ok(object.clone())
}

/// Replace or insert one marker entry and return the normalized JSON document.
fn splice_proto_entry_text(
    doc_text: Option<&str>,
    command: &str,
    entry_pretty: &str,
) -> anyhow::Result<String> {
    validate_command_name(command)?;
    let entry: serde_json::Value = serde_json::from_str(entry_pretty)
        .with_context(|| format!("invalid marker entry for command {command:?}"))?;
    anyhow::ensure!(entry.is_object(), "marker entry must be an object");
    let mut doc = match doc_text {
        Some(text) => parse_marker(text)?,
        None => serde_json::Map::new(),
    };
    doc.insert(command.to_string(), entry);
    Ok(serde_json::to_string_pretty(&doc)?)
}

pub(crate) fn write_json_atomic_v2(path: &std::path::Path, content: &str) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let tmp = path.with_extension("tmp");
    let payload = crate::crypto::protect(content.as_bytes())
        .map_err(|e| anyhow::anyhow!("failed to encrypt {}: {e}", path.display()))?;
    std::fs::write(&tmp, &payload)?;
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e).with_context(|| format!("atomic replace of {} failed", path.display()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO_ENTRIES: &str = "{\n  \"alpha\": {},\n  \"beta\": {}\n}";

    fn keys(text: &str) -> Vec<String> {
        let v: serde_json::Value = serde_json::from_str(text).expect("result must stay valid json");
        let mut k: Vec<String> = v.as_object().expect("object").keys().cloned().collect();
        k.sort();
        k
    }

    #[test]
    fn splice_replaces_and_appends_entries() {
        assert_eq!(
            splice_proto_entry_text(Some(TWO_ENTRIES), "alpha", "{}").unwrap(),
            TWO_ENTRIES
        );
        let added = splice_proto_entry_text(Some(TWO_ENTRIES), "gamma", "{}").unwrap();
        assert_eq!(
            added,
            "{\n  \"alpha\": {},\n  \"beta\": {},\n  \"gamma\": {}\n}"
        );
        assert_eq!(keys(&added), ["alpha", "beta", "gamma"]);
        let replaced =
            splice_proto_entry_text(Some(TWO_ENTRIES), "beta", "{\n  \"n\": 1\n}").unwrap();
        assert_eq!(
            replaced,
            "{\n  \"alpha\": {},\n  \"beta\": {\n    \"n\": 1\n  }\n}"
        );
        assert_eq!(
            splice_proto_entry_text(None, "alpha", "{}").unwrap(),
            "{\n  \"alpha\": {}\n}"
        );
    }

    #[test]
    fn splice_remove_handles_both_comma_directions() {
        let first = splice_remove_entry_text(TWO_ENTRIES, "alpha").unwrap();
        assert_eq!(first, "{\n  \"beta\": {}\n}");
        assert_eq!(keys(&first), ["beta"]);
        let last = splice_remove_entry_text(TWO_ENTRIES, "beta").unwrap();
        assert_eq!(last, "{\n  \"alpha\": {}\n}");
        assert_eq!(keys(&last), ["alpha"]);
        assert_eq!(
            splice_remove_entry_text(TWO_ENTRIES, "gamma").unwrap(),
            TWO_ENTRIES
        );
    }

    #[test]
    fn splice_rejects_non_object_marker_values() {
        assert!(splice_proto_entry_text(Some("{\"a\": 1}"), "b", "{}").is_err());
        assert!(splice_remove_entry_text("{\"a\": 1}", "a").is_err());
        assert!(splice_proto_entry_text(Some("[1, 2]"), "b", "{}").is_err());
    }

    #[test]
    fn splice_rejects_unusable_command_names() {
        for bad in ["", "a\"b", "a\\b"] {
            assert!(splice_proto_entry_text(Some(TWO_ENTRIES), bad, "{}").is_err());
            assert!(splice_remove_entry_text(TWO_ENTRIES, bad).is_err());
        }
    }
}
