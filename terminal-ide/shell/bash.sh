command rm -rf -- "$IDE_STARTUP_DIR"
unset IDE_STARTUP_DIR
# Loaded after the user's bashrc. PS0 runs once before an interactive command.
[[ -f ~/.bashrc ]] && source ~/.bashrc
# PS0 was introduced in Bash 4.4. Older Bash remains a raw terminal.
if (( BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 4) )); then return; fi
__ide_precmd() {
    local ide_status=$?
    printf '\033]133;D;%d\007\033]7;file://localhost%s\007\033]133;A\007' "$ide_status" "$PWD"
    return "$ide_status"
}
# Preserve both scalar and array PROMPT_COMMAND forms.
if [[ $(declare -p PROMPT_COMMAND 2>/dev/null) == 'declare -a'* ]]; then
    PROMPT_COMMAND=(__ide_precmd "${PROMPT_COMMAND[@]}")
else
    PROMPT_COMMAND="__ide_precmd${PROMPT_COMMAND:+; $PROMPT_COMMAND}"
fi
PS0=$'\033]133;C\007'"${PS0-}"
PS1="${PS1-\$ }"$'\[\033]133;B\007\]'
