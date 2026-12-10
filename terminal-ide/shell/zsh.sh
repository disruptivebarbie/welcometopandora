command rm -rf -- "$IDE_STARTUP_DIR"
unset IDE_STARTUP_DIR
# Restore the user's startup directory before loading their configuration.
ZDOTDIR=$IDE_ORIGINAL_ZDOTDIR
unset IDE_ORIGINAL_ZDOTDIR
[[ -f "$ZDOTDIR/.zshrc" ]] && source "$ZDOTDIR/.zshrc"
# Zsh prints its partial-line marker and padding before precmd. Finish the
# receipt before that display-only output, while preserving the user's marker.
PROMPT_EOL_MARK=$'%{\033]133;D;%?\007%}'"${PROMPT_EOL_MARK-'%B%S%#%s%b'}"
autoload -Uz add-zsh-hook
__ide_precmd() { local ide_status=$?; printf '\033]133;D;%d\007\033]7;file://localhost%s\007\033]133;A\007' "$ide_status" "$PWD"; }
__ide_preexec() { printf '\033]133;C\007'; }
add-zsh-hook precmd __ide_precmd
add-zsh-hook preexec __ide_preexec
PS1="${PS1}"$'%{\033]133;B\007%}'
