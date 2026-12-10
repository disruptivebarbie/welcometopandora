# Preserve .zshenv while routing this shell's .zshrc through the integration.
ZDOTDIR=$IDE_ORIGINAL_ZDOTDIR
[[ -f "$ZDOTDIR/.zshenv" ]] && source "$ZDOTDIR/.zshenv"
IDE_ORIGINAL_ZDOTDIR=$ZDOTDIR
ZDOTDIR=$IDE_STARTUP_DIR
