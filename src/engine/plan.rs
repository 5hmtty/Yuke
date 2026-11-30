//! Per-command routing plan.
//!
//! `CommandConfig` is the parsed configuration; the live path needs it reshaped. It used to hold
//! seven parallel tables keyed by command name (`command_to_key`, `command_to_mode`,
//! `command_to_macro`, `command_to_reentry`, `command_to_hold_repeat`, `command_to_tap_hold`,
//! `command_to_mutex`), each filled by hand in `from_config` and each able to go stale on its own:
//! adding one per-command field meant touching the config struct, the processor field, the builder
//! and every reader.
//!
//! `CommandPlan` is that projection: one record per command, built once per engine reload.

use crate::config::{CommandConfig, CommandMode, MacroAction, Reentry};
use std::collections::HashMap;

/// Everything the live path needs to know about one command.
#[derive(Debug, Clone)]
pub struct CommandPlan {
    /// Key to press (empty = no key configured, which a toggle cannot run without)
    pub key: String,
    pub mode: CommandMode,
    /// Hold route: 0 = keep the key down until release, > 0 = repeat-press interval (ms)
    pub hold_repeat_ms: u32,
    /// Tap: key-down duration before the release (ms)
    pub tap_hold_ms: u32,
    /// Macro sequence (empty unless mode == Macro)
    pub macro_actions: Vec<MacroAction>,
    /// What a second trigger does while the first instance still runs
    pub reentry: Reentry,
    /// Commands this one releases on trigger (symmetric, sorted, deduped)
    pub mutex_peers: Vec<String>,
}

impl CommandPlan {
    /// The mode the dispatcher can actually run. A toggle without a key, or a macro without
    /// actions, cannot run as itself and degrades to a plain tap. `config` already rejects an empty
    /// macro array, so the second clause is defensive -- but keeping both here means the dispatcher
    /// never has to know *why* a command is not what its `mode` says.
    pub fn effective_mode(&self) -> CommandMode {
        match self.mode {
            CommandMode::Toggle if self.key.is_empty() => CommandMode::Tap,
            CommandMode::Macro if self.macro_actions.is_empty() => CommandMode::Tap,
            m => m,
        }
    }

    /// Whether this command takes the sustained-hold route (decided by the mode alone: a hold with
    /// no key is still routed to hold, where `emit_hold_events` drops it).
    pub fn is_hold(&self) -> bool {
        self.mode == CommandMode::Hold
    }
}

/// Build the plans: the single projection of `CommandConfig` into runtime form.
///
/// `mutex_sets` is expanded symmetrically here (a set is one list; every member releases every
/// other member), so no reader has to remember that the table is symmetric.
pub fn build(cfg: &CommandConfig) -> HashMap<String, CommandPlan> {
    let mut mutex: HashMap<String, Vec<String>> = HashMap::new();
    for (name, peers) in cfg.mutex_sets.iter() {
        for p in peers {
            if p == name {
                continue;
            }
            mutex.entry(name.clone()).or_default().push(p.clone());
            mutex.entry(p.clone()).or_default().push(name.clone());
        }
    }
    for v in mutex.values_mut() {
        v.sort();
        v.dedup();
    }
    cfg.commands
        .iter()
        .map(|(name, c)| {
            let spec = cfg.macro_seqs.get(name);
            let plan = CommandPlan {
                key: c.key.clone(),
                mode: c.mode,
                hold_repeat_ms: c.hold_repeat_ms,
                tap_hold_ms: c.tap_hold_ms,
                macro_actions: spec.map(|s| s.actions.clone()).unwrap_or_default(),
                reentry: spec.map(|s| s.reentry).unwrap_or_default(),
                mutex_peers: mutex.get(name).cloned().unwrap_or_default(),
            };
            (name.clone(), plan)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MacroSpec;

    fn command(key: &str, mode: CommandMode) -> crate::config::Command {
        crate::config::Command {
            key: key.to_string(),
            mode,
            hold_repeat_ms: 0,
            tap_hold_ms: 30,
        }
    }

    fn cfg_with(
        cmds: Vec<(&str, crate::config::Command)>,
        macros: Vec<(&str, MacroSpec)>,
        mutex: Vec<(&str, Vec<&str>)>,
    ) -> CommandConfig {
        CommandConfig {
            commands: cmds.into_iter().map(|(n, c)| (n.to_string(), c)).collect(),
            gate: crate::config::GateConfig::default(),
            macro_seqs: macros
                .into_iter()
                .map(|(n, s)| (n.to_string(), s))
                .collect(),
            mutex_sets: mutex
                .into_iter()
                .map(|(n, v)| (n.to_string(), v.into_iter().map(str::to_string).collect()))
                .collect(),
        }
    }

    /// One plan per command, carrying every field the dispatcher reads (the point of the type:
    /// nothing downstream re-reads the config, so a missing field here cannot be papered over).
    #[test]
    fn build_carries_every_field() {
        let cfg = cfg_with(
            vec![
                ("walk", command("W", CommandMode::Hold)),
                ("macro_cmd", command("", CommandMode::Macro)),
                ("tap", command("T", CommandMode::Tap)),
            ],
            vec![(
                "macro_cmd",
                MacroSpec {
                    actions: vec![MacroAction::Press("B".into())],
                    reentry: Reentry::Interrupt,
                },
            )],
            vec![("walk", vec!["tap", "walk"])],
        );
        let plans = build(&cfg);

        let walk = &plans["walk"];
        assert_eq!(walk.key, "W");
        assert!(walk.is_hold(), "mode is copied verbatim");
        assert_eq!(walk.tap_hold_ms, 30);

        let m = &plans["macro_cmd"];
        assert_eq!(m.macro_actions, [MacroAction::Press("B".into())]);
        assert_eq!(m.reentry, Reentry::Interrupt);
        assert_eq!(m.effective_mode(), CommandMode::Macro);

        // A command outside macro_seqs gets no actions and the default policy
        assert!(plans["tap"].macro_actions.is_empty());
        assert_eq!(plans["tap"].reentry, Reentry::Ignore);

        // mutex_sets is symmetric and self-references are dropped
        assert_eq!(walk.mutex_peers, ["tap"]);
        assert_eq!(plans["tap"].mutex_peers, ["walk"]);
    }

    /// A macro peer that is not an enabled command still appears in the enabled side's list
    /// (it is unreachable as a trigger, but the list must not depend on the other plan existing).
    #[test]
    fn build_keeps_peers_that_are_not_configured_commands() {
        let cfg = cfg_with(
            vec![("a", command("A", CommandMode::Tap))],
            vec![],
            vec![("a", vec!["ghost"])],
        );
        assert_eq!(build(&cfg)["a"].mutex_peers, ["ghost"]);
    }

    /// The two degradations to tap: a toggle cannot run without a key, a macro cannot run without
    /// actions. Everything else is returned as configured.
    #[test]
    fn effective_mode_degrades_only_when_the_mode_cannot_run() {
        let cases = [
            (CommandMode::Tap, "K", 0, CommandMode::Tap),
            (CommandMode::Toggle, "K", 0, CommandMode::Toggle),
            (CommandMode::Toggle, "", 0, CommandMode::Tap),
            (CommandMode::Hold, "", 0, CommandMode::Hold),
            (CommandMode::Macro, "", 1, CommandMode::Macro),
            (CommandMode::Macro, "", 0, CommandMode::Tap),
        ];
        for (mode, key, actions, want) in cases {
            let plan = CommandPlan {
                key: key.to_string(),
                mode,
                hold_repeat_ms: 0,
                tap_hold_ms: 30,
                macro_actions: vec![MacroAction::Press("B".into()); actions],
                reentry: Reentry::Ignore,
                mutex_peers: Vec::new(),
            };
            assert_eq!(
                plan.effective_mode(),
                want,
                "mode={mode:?} key={key:?} actions={actions}"
            );
        }
    }

    /// Mutex peers are deduplicated: the same pair listed in two sets would otherwise release twice.
    #[test]
    fn build_dedupes_repeated_mutex_pairs() {
        let cfg = cfg_with(
            vec![
                ("a", command("A", CommandMode::Tap)),
                ("b", command("B", CommandMode::Tap)),
            ],
            vec![],
            vec![("a", vec!["b"]), ("b", vec!["a"])],
        );
        let plans = build(&cfg);
        assert_eq!(plans["a"].mutex_peers, ["b"]);
        assert_eq!(plans["b"].mutex_peers, ["a"]);
    }
}
