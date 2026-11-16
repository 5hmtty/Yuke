//! Template marker I/O: `embed_proto_v2.json` and the per-command generation entry points.
//!
//! The marker file records **which commands have a template** (`{cmd:{}}`); the acoustic numbers live in
//! `nuclei_cache`. This module owns the file: classification of a recording's filename to a command id,
//! whole-directory regeneration (`gen_embed_proto`), single-command regeneration
//! (`gen_embed_proto_single`), removal, and the text-level entry splice that keeps every other
//! command's bytes untouched (so a single-command update does not rewrite the whole document).
//!
//! Files are written through `write_json_atomic_v2` (encrypt -> temp -> rename), which the cache and
//! proto_meta also use.

use super::*;

pub(crate) fn classify_recording(fname: &str, ids: &[String]) -> String {
    let mut best: Option<&str> = None;
    for id in ids {
        let pref = format!("{id}_");
        if fname.starts_with(&pref) && best.is_none_or(|b| id.len() > b.len()) {
            best = Some(id);
        }
    }
    match best {
        Some(id) => id.to_string(),
        None => fname.split('_').next().unwrap_or("").to_string(),
    }
}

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
/// other commands' entries are preserved byte for byte (text-level entry replacement plus atomic write-back).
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
/// embed_proto_v2.json (atomic replacement). If the file exists, replace the entry at text level (other bytes unchanged);
/// otherwise create a document containing only that command.
fn update_proto_entry(model_dir: &str, command: &str, entry_pretty: &str) -> anyhow::Result<()> {
    let path = std::path::Path::new(model_dir).join("embed_proto_v2.json");
    // L1 dual-compatible read (ciphertext or plaintext both serve as the base for a text-level entry replacement)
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

/// Deletion variant of splice_proto_entry_text (pure function, unit-testable): remove `command`'s whole entry line
/// (from the start of the entry's line through the end of its value) and fix the seam -- a non-final entry also drops its trailing comma;
/// a final entry drops the trailing comma left by the previous one. A missing entry -> the input comes back unchanged (idempotent).
fn splice_remove_entry_text(text: &str, command: &str) -> anyhow::Result<String> {
    anyhow::ensure!(
        !command.is_empty() && !command.contains('"') && !command.contains('\\'),
        "invalid character in the command name: {command:?}"
    );
    let Some((key_start, _val_start, val_end)) = find_top_level_entry(text, command) else {
        return Ok(text.to_string());
    };
    let line_start = text[..key_start].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let rest = &text[val_end..];
    if let Some(p) = rest.find(',') {
        if rest[..p].chars().all(|c| c.is_ascii_whitespace()) {
            // Non-final entry: drop the trailing comma together with the entry, leaving every other byte as it was
            return Ok(format!("{}{}", &text[..line_start], &rest[p + 1..]));
        }
    }
    // Final entry (value followed directly by the closing '}'): drop the previous entry's trailing comma and re-attach the closing brace
    let close_in_rest = rest
        .find('}')
        .ok_or_else(|| anyhow::anyhow!("embed_proto_v2.json has no closing root brace"))?;
    let before = text[..line_start].trim_end();
    let before = before.strip_suffix(',').unwrap_or(before);
    Ok(format!("{}\n{}", before, &rest[close_in_rest..]))
}

/// Core of entry-level text replacement in embed_proto_v2.json (pure function, unit-testable):
/// `doc_text` = the existing file content (None = create); `entry_pretty` = the serialized text of the new entry
/// (indent base 0). Returns the whole document after replacing or inserting `command`'s entry, **with every byte
/// outside the target entry preserved**.
fn splice_proto_entry_text(
    doc_text: Option<&str>,
    command: &str,
    entry_pretty: &str,
) -> anyhow::Result<String> {
    anyhow::ensure!(
        !command.is_empty() && !command.contains('"') && !command.contains('\\'),
        "invalid character in the command name: {command:?}"
    );
    let Some(text) = doc_text else {
        // New file: only that command (the value gains one level of indentation)
        return Ok(format!(
            "{{\n  \"{command}\": {}\n}}",
            reindent_pretty(entry_pretty, "  ")
        ));
    };
    // The existing document must be a valid json object
    let parsed: serde_json::Value = serde_json::from_str(text).map_err(|e| {
        anyhow::anyhow!("failed to parse the existing embed_proto_v2.json (run a full generation to repair it): {e}")
    })?;
    anyhow::ensure!(
        parsed.is_object(),
        "the top level of embed_proto_v2.json is not an object"
    );
    // Find the span of the target key's entry (a text-level scan, avoiding a full re-serialization)
    if let Some((key_start, val_start, val_end)) = find_top_level_entry(text, command) {
        // Indentation of the line holding the target entry (the value starts on the same line as the key)
        let line_start = text[..key_start].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let indent: String = text[line_start..]
            .chars()
            .take_while(|c| c.is_whitespace())
            .collect();
        return Ok(format!(
            "{}{}{}",
            &text[..val_start],
            reindent_pretty(entry_pretty, &indent),
            &text[val_end..]
        ));
    }
    // Missing -> insert at the end of the root object (keeping other bytes; matches the existing trailing newline and indent style)
    let close = text
        .rfind('}')
        .with_context(|| "embed_proto_v2.json: trailing bytes after the root object")?;
    let before = &text[..close];
    let trim_len = before.trim_end().len();
    anyhow::ensure!(trim_len > 0, "embed_proto_v2.json is an empty document");
    let last_line_start = before[..trim_len].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let indent: String = before[last_line_start..trim_len]
        .chars()
        .take_while(|c| c.is_whitespace())
        .collect();
    if before.as_bytes()[trim_len - 1] == b'{' {
        // Empty object {} or a single newline between the braces
        return Ok(format!(
            "{{\n  \"{command}\": {}{}",
            reindent_pretty(entry_pretty, "  "),
            &text[close..]
        ));
    }
    Ok(format!(
        "{},\n{}\"{}\": {}{}",
        &before[..trim_len],
        indent,
        command,
        reindent_pretty(entry_pretty, &indent),
        &text[close..]
    ))
}

/// Deepen the whole to_string_pretty output (indent base 0) by `indent` (not the first line -- the value shares the key's line)
fn reindent_pretty(val_pretty: &str, indent: &str) -> String {
    let mut out = String::with_capacity(val_pretty.len() + indent.len() * 4);
    for (n, line) in val_pretty.split('\n').enumerate() {
        if n > 0 {
            out.push('\n');
            out.push_str(indent);
        }
        out.push_str(line);
    }
    out
}

/// Top-level key scan: returns (key start, value start, value end) -- the value span excludes the trailing comma and whitespace.
/// Only recognizes `"k": v` top-level keys (the embed_proto_v2.json shape; a minimal scanner, no json-span library needed).
fn find_top_level_entry(text: &str, key: &str) -> Option<(usize, usize, usize)> {
    let b = text.as_bytes();
    let mut i = 0usize;
    macro_rules! skip_ws {
        () => {
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
        };
    }
    skip_ws!();
    if i >= b.len() || b[i] != b'{' {
        return None;
    }
    i += 1;
    loop {
        skip_ws!();
        if i >= b.len() || b[i] == b'}' {
            return None; // Key missing / early end
        }
        if b[i] != b'"' {
            return None; // Invalid structure
        }
        let key_start = i;
        i += 1;
        let ks = i;
        while i < b.len() && b[i] != b'"' {
            if b[i] == b'\\' {
                i += 1;
            }
            i += 1;
        }
        if i >= b.len() {
            return None;
        }
        let k = &text[ks..i];
        i += 1; // Skip past the key's closing quote
        skip_ws!();
        if i >= b.len() || b[i] != b':' {
            return None;
        }
        i += 1;
        skip_ws!();
        let val_start = i;
        // Value span: bracket-depth counting plus string awareness
        let mut depth = 0i32;
        let mut in_str = false;
        while i < b.len() {
            let c = b[i];
            if in_str {
                if c == b'\\' {
                    i += 2;
                    continue;
                }
                if c == b'"' {
                    in_str = false;
                }
            } else {
                match c {
                    b'"' => in_str = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            i += 1;
                            if k == key {
                                return Some((key_start, val_start, i));
                            }
                            break;
                        }
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        if i >= b.len() {
            return None;
        }
        skip_ws!();
        if i < b.len() && b[i] == b',' {
            i += 1;
            continue;
        }
        if i < b.len() && b[i] == b'}' {
            return None; // Key missing (closing root object)
        }
        return None; // Invalid structure
    }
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

    /// The pretty shape `gen_embed_proto` writes (2-space indent, one entry per line).
    const TWO_ENTRIES: &str = "{\n  \"alpha\": {},\n  \"beta\": {}\n}";

    fn keys(text: &str) -> Vec<String> {
        let v: serde_json::Value = serde_json::from_str(text).expect("result must stay valid json");
        let mut k: Vec<String> = v.as_object().expect("object").keys().cloned().collect();
        k.sort();
        k
    }

    /// The text-level scanner is what makes a single-command update cheap: it must find the value span of
    /// a top-level key while skipping nested braces and brackets. The marker's values are always objects.
    #[test]
    fn find_top_level_entry_spans_the_value_only() {
        let doc = "{\n  \"a\": {\"x\": {\"y\": 1}},\n  \"b\": [1, {\"z\": 2}]\n}";
        let (ks, vs, ve) = find_top_level_entry(doc, "a").expect("a is present");
        assert_eq!(&doc[ks..vs], "\"a\": ");
        assert_eq!(
            &doc[vs..ve],
            "{\"x\": {\"y\": 1}}",
            "nested braces stay inside"
        );
        let (_, vs, ve) = find_top_level_entry(doc, "b").expect("b is present");
        assert_eq!(
            &doc[vs..ve],
            "[1, {\"z\": 2}]",
            "nested brackets stay inside"
        );
        // Missing key / not an object / broken structure
        assert!(find_top_level_entry(doc, "nope").is_none());
        assert!(find_top_level_entry("[1, 2]", "a").is_none());
        assert!(find_top_level_entry("{\"a\": 1,", "a").is_none());
        // Known limitation (recorded, not fixed, in REVIEW-ITEMS): a scalar value is reported as missing
        // because the scanner only closes on a bracket returning to depth 0. The marker's shape makes this
        // unreachable, but a scalar marker would make the caller append a duplicate key.
        assert!(find_top_level_entry("{\"a\": 1}", "a").is_none());
    }

    /// `reindent_pretty` deepens every line but the first (the value shares the key's line).
    #[test]
    fn reindent_pretty_keeps_the_first_line_flat() {
        assert_eq!(reindent_pretty("{}", "  "), "{}");
        assert_eq!(
            reindent_pretty("{\n  \"x\": 1\n}", "\t"),
            "{\n\t  \"x\": 1\n\t}"
        );
    }

    /// Rewriting an entry leaves every other byte alone; the same goes for inserting a new one.
    #[test]
    fn splice_replaces_and_appends_without_touching_other_entries() {
        // Replacing with the text already there is a no-op, byte for byte
        assert_eq!(
            splice_proto_entry_text(Some(TWO_ENTRIES), "alpha", "{}").unwrap(),
            TWO_ENTRIES
        );
        // Inserting appends after the last entry and fixes the comma. Note the closing brace lands on the
        // new entry's line: the append path copies `text[close..]` verbatim (a pre-existing formatting quirk,
        // recorded in REVIEW-ITEMS -- valid json, one line less pretty than the rest).
        let added = splice_proto_entry_text(Some(TWO_ENTRIES), "gamma", "{}").unwrap();
        assert_eq!(
            added,
            "{\n  \"alpha\": {},\n  \"beta\": {},\n  \"gamma\": {}}"
        );
        assert_eq!(keys(&added), ["alpha", "beta", "gamma"]);
        // A multi-line value is re-indented to the document's indent
        let replaced =
            splice_proto_entry_text(Some(TWO_ENTRIES), "beta", "{\n  \"n\": 1\n}").unwrap();
        assert_eq!(
            replaced,
            "{\n  \"alpha\": {},\n  \"beta\": {\n    \"n\": 1\n  }\n}"
        );
        // Creating a document from scratch yields exactly the shape gen_embed_proto writes
        assert_eq!(
            splice_proto_entry_text(None, "alpha", "{}").unwrap(),
            "{\n  \"alpha\": {}\n}"
        );
    }

    /// Removal has to fix the seam in both directions (a non-final entry loses its own comma, a final one
    /// loses the previous entry's comma) and must be idempotent for a missing key.
    #[test]
    fn splice_remove_handles_both_comma_directions() {
        // The removed entry's line goes, but the newline that followed it stays: a blank line is left
        // behind (pre-existing quirk, recorded in REVIEW-ITEMS -- repeated removals accumulate empty lines).
        let first = splice_remove_entry_text(TWO_ENTRIES, "alpha").unwrap();
        assert_eq!(first, "{\n\n  \"beta\": {}\n}");
        assert_eq!(keys(&first), ["beta"]);
        let last = splice_remove_entry_text(TWO_ENTRIES, "beta").unwrap();
        assert_eq!(last, "{\n  \"alpha\": {}\n}");
        assert_eq!(keys(&last), ["alpha"]);
        // Missing key: the input comes back unchanged (removal is idempotent)
        assert_eq!(
            splice_remove_entry_text(TWO_ENTRIES, "gamma").unwrap(),
            TWO_ENTRIES
        );
    }

    /// Empty names and names that would need escaping are rejected before any string surgery.
    #[test]
    fn splice_rejects_unusable_command_names() {
        for bad in ["", "a\"b", "a\\b"] {
            assert!(
                splice_proto_entry_text(Some(TWO_ENTRIES), bad, "{}").is_err(),
                "splice_proto_entry_text must reject {bad:?}"
            );
            assert!(
                splice_remove_entry_text(TWO_ENTRIES, bad).is_err(),
                "splice_remove_entry_text must reject {bad:?}"
            );
        }
    }
}
