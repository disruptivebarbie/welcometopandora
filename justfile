[positional-arguments]
show-off *args:
    python3 tools/show_off.py --repo . "$@"

show-off-build:
    cargo build --locked --manifest-path terminal-ide/Cargo.toml --target-dir .show-off-target
    cargo build --locked --manifest-path terminal-tui/Cargo.toml --target-dir .show-off-target

show-off-preview:
    python3 tools/show_off.py --preview
