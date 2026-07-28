#!/usr/bin/env bash
# pre-commit hook: branch name validation and naming guidance.
# Installed as a local hook in .pre-commit-config.yaml.
#
# Blocks commits to protected branches and enforces the
# <type>/<kebab-description> branch naming convention.

set -euo pipefail

ALLOWED_TYPES="feat fix refactor test docs chore perf style"
PROTECTED_BRANCHES="main master"

# --- helpers ---------------------------------------------------------------

log_error() {
    printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2
}

log_warn() {
    printf '\033[1;33mWARN:\033[0m %s\n' "$*" >&2
}

log_info() {
    printf '\033[1;36mINFO:\033[0m %s\n' "$*" >&2
}

# Convert a string to kebab-case (lowercase, spaces/special chars → hyphens).
to_kebab() {
    local input="$1"
    # lowercase, replace non-alphanumeric with hyphens, collapse runs, trim edges
    printf '%s' "$input" \
        | tr '[:upper:]' '[:lower:]' \
        | sed 's/[^a-z0-9]/-/g' \
        | sed 's/-\{2,\}/-/g' \
        | sed 's/^-//; s/-$//'
}

# --- main ------------------------------------------------------------------

BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "")"

if [[ -z "$BRANCH" ]]; then
    log_error "Could not determine current branch (detached HEAD?)."
    exit 1
fi

# 1. Check protected branches ------------------------------------------------
for protected in $PROTECTED_BRANCHES; do
    if [[ "$BRANCH" == "$protected" ]]; then
        log_error "Cannot commit directly to '${BRANCH}'."
        echo ""
        log_info "Create a feature branch first:"
        echo ""
        printf '    \033[2m# Pick a type and describe what you are doing:\033[0m\n'
        printf '    \033[2m#   %s\033[0m\n\n' "$(echo "$ALLOWED_TYPES" | tr ' ' ' | ')"
        echo "    git checkout -b feat/<your-description>"
        exit 1
    fi
done

# 2. Validate branch format --------------------------------------------------
# Pattern: <type>/<kebab-case-description>
# Description must be non-empty, lowercase alphanumeric + hyphens.
BRANCH_REGEX="^(feat|fix|refactor|test|docs|chore|perf|style)/[a-z0-9]([a-z0-9-]*[a-z0-9])?$"

if [[ ! "$BRANCH" =~ $BRANCH_REGEX ]]; then
    log_error "Branch '${BRANCH}' does not match the naming convention."
    echo ""
    log_info "Expected format: <type>/<kebab-case-description>"
    printf "    Allowed types: %s\n\n" "$(echo "$ALLOWED_TYPES" | sed 's/ /, /g')"

    # Try to suggest a proper name from the commit message.
    COMMIT_MSG=""
    if [[ -f .git/COMMIT_EDITMSG ]]; then
        COMMIT_MSG="$(head -n 1 .git/COMMIT_EDITMSG)"
    fi

    if [[ -n "$COMMIT_MSG" ]]; then
        # Extract conventional commit type (e.g. "feat(granules):" → "feat")
        CONV_TYPE=""
        DESC=""
        CONV_WITH_SCOPE="^(feat|fix|refactor|test|docs|chore|perf|style)(\\([^)]*\\))?:[[:space:]]*(.*)"
        CONV_NO_SCOPE="^(feat|fix|refactor|test|docs|chore|perf|style):[[:space:]]*(.*)"
        if [[ "$COMMIT_MSG" =~ $CONV_WITH_SCOPE ]]; then
            CONV_TYPE="${BASH_REMATCH[1]}"
            DESC="${BASH_REMATCH[3]}"
        elif [[ "$COMMIT_MSG" =~ $CONV_NO_SCOPE ]]; then
            CONV_TYPE="${BASH_REMATCH[1]}"
            DESC="${BASH_REMATCH[2]}"
        fi

        if [[ -n "$CONV_TYPE" && -n "$DESC" ]]; then
            SUGGESTED="$(to_kebab "$DESC")"
            echo "    git checkout -b ${CONV_TYPE}/${SUGGESTED}"
        else
            # No conventional commit type found — suggest based on branch content
            # or just show the format.
            log_warn "Could not parse a conventional commit type from the message."
            echo "    git checkout -b feat/<description>"
        fi
    else
        echo "    git checkout -b feat/<description>"
    fi

    exit 1
fi

# 3. Warn on minor infractions (non-blocking) --------------------------------
# e.g. uppercase letters in the description part
DESC_PART="${BRANCH#*/}"
if [[ "$DESC_PART" =~ [A-Z] ]]; then
    LOWER="$(to_kebab "$DESC_PART")"
    TYPE_PART="${BRANCH%%/*}"
    log_warn "Branch '${BRANCH}' has uppercase in description."
    printf '    Consider: %s/%s\n\n' "$TYPE_PART" "$LOWER"
fi

# All checks passed.
exit 0
