**English** | [简体中文](README.zh-CN.md)

# Yuke

An offline voice-command tool for Windows. Say a short word and it sends a keystroke, a key combination, or a macro. Built for people who cannot use a keyboard comfortably, or who need hands-free input.

Recognition runs entirely on-device and sends no audio anywhere. The only outbound request is the manual "Check for updates" action. Commands, recordings and templates stay local and are stored encrypted.

## Features

- **Custom recordings** — record a few takes per command and it starts triggering
- **Single-word triggering** — one syllable is enough, even for words that sound alike; multi-character and multi-syllable commands work too
- **Continuous triggering** — keep speaking commands back-to-back without restarting recognition
- **Sustained hold** — hold a key while you keep vocalizing, with an optional repeat-press interval per command
- **Key HUD** — optional semi-transparent, click-through overlay showing the held key and the last key
- **Flexible key behaviour** — tap, hold-to-toggle, or a full macro sequence
- **Command organisation** — mutually exclusive groups, command groups, a global hotkey, or a voice toggle

## Install

Download the latest `Yuke-<version>.zip` from [Releases](https://github.com/5hmtty/Yuke/releases), unpack it anywhere, and run `yuke.exe`. There is no installer: settings, recordings and templates live in `UserData/` next to the executable.

## Build

Building requires Rust stable (MSVC). Running requires Windows 10/11. The UI asks for administrator rights at launch, because SendInput from a non-elevated process is blocked while the foreground window runs elevated.

```bat
cargo build --release
powershell -ExecutionPolicy Bypass -File packaging/package_dist.ps1
dist\Yuke-<version>\yuke.exe
```

- The packaging script builds `yuke.pak` (standard and noise-robust encoders; Silero VAD is bundled) and assembles the distribution directory. Runtime dependencies such as `onnxruntime.dll` are taken from `packaging/redist/`.
- Tests must run serially, as they use the audio device and temporary directories: `cargo test --all-targets -- --test-threads=1`.
- For development the app can also run unpackaged: `xcopy /E /I assets\model target\release\model` and `copy packaging\redist\*.dll target\release\` (the pak takes precedence over the loose model files).
- Pushing a semver tag such as `x.y.z` triggers CI to build and publish a release.

## Getting started

1. Settings → Audio: select a microphone.
2. Commands → "+ New command": give it a name, record about three takes, rebuild the voice template, then capture the key.
3. Back on the home page, press "Start recognition" and say the word.

## Documentation

- Architecture, data flow and CLI diagnostics: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Data handling: [PRIVACY.md](PRIVACY.md)

## License

MIT — see [LICENSE](LICENSE). Sources and licences of models and assets: [ATTRIBUTIONS.md](ATTRIBUTIONS.md).
