#!/bin/bash

SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY=()

if [[ -n "${SKILL_SP_TRAINER_EXTRA_ARGS:-}" ]]; then
    read -r -a SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY <<< "$SKILL_SP_TRAINER_EXTRA_ARGS"
fi

if [[ -n "${SKILL_SP_TRAINER_EXTRA_ARGS_FILE:-}" ]]; then
    if [[ ! -f "$SKILL_SP_TRAINER_EXTRA_ARGS_FILE" ]]; then
        echo "SKILL_SP_TRAINER_EXTRA_ARGS_FILE does not exist: $SKILL_SP_TRAINER_EXTRA_ARGS_FILE" >&2
        exit 1
    fi

    while IFS= read -r trainer_arg || [[ -n "$trainer_arg" ]]; do
        [[ -z "$trainer_arg" || "$trainer_arg" == \#* ]] && continue
        SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY+=("$trainer_arg")
    done < "$SKILL_SP_TRAINER_EXTRA_ARGS_FILE"
fi

print_trainer_extra_args() {
    if [[ "${#SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}" -eq 0 ]]; then
        return
    fi

    echo "Additional trainer overrides:"
    printf '  %s\n' "${SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}"
}
