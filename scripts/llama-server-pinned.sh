#!/usr/bin/env bash
# File: llama-server-pinned.sh
# Description: Fail-closed llama-server wrapper that verifies and enforces --chat-template-file via weightsentry.
# Created: 2026-12-04
# Last updated: 2026-12-04

set -euo pipefail

# Clear caller environment variables that could bypass template pinning or Jinja execution
unset LLAMA_ARG_CHAT_TEMPLATE LLAMA_ARG_CHAT_TEMPLATE_FILE LLAMA_ARG_JINJA LLAMA_ARG_NO_JINJA WEIGHTSENTRY_PIN_DISABLE

WEIGHTSENTRY_BIN="${WEIGHTSENTRY_BIN:-weightsentry}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
TRUSTED_DIR="${WEIGHTSENTRY_TRUSTED_DIR:-$HOME/.config/weightsentry/trusted_templates}"

TEMPLATE_FAMILY=""
CHECK_ONLY=0
FORWARD_ARGS=()

usage() {
  cat >&2 <<'EOF'
Usage: llama-server-pinned.sh --template-family <family> [--trusted-dir <dir>] [--llama-bin <path>] [--weightsentry-bin <path>] [--check-only] -- [llama-server args...]

Enforces L2 Template Pinning via:
  weightsentry verify-pin --family <family> --trusted-dir <dir> --resolve-llama-template
and appends `--jinja --chat-template-file <pinned_template>` after forwarded llama-server args.

Refuses caller-supplied `--chat-template*`, `--no-jinja`, `--override-kv`/`-okv`, and clears
`LLAMA_ARG_CHAT_TEMPLATE*`, `LLAMA_ARG_JINJA`, `LLAMA_ARG_NO_JINJA`, and `WEIGHTSENTRY_PIN_DISABLE`.

Environment overrides:
  WEIGHTSENTRY_BIN          Path or command name for weightsentry CLI (default: weightsentry)
  LLAMA_SERVER_BIN          Path or command name for llama-server binary (default: llama-server)
  WEIGHTSENTRY_TRUSTED_DIR  Trusted template directory containing manifest.json
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --template-family|--family)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      TEMPLATE_FAMILY="$2"
      shift 2
      ;;
    --template-family=*)
      TEMPLATE_FAMILY="${1#*=}"
      shift
      ;;
    --family=*)
      TEMPLATE_FAMILY="${1#*=}"
      shift
      ;;
    --trusted-dir)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      TRUSTED_DIR="$2"
      shift 2
      ;;
    --trusted-dir=*)
      TRUSTED_DIR="${1#*=}"
      shift
      ;;
    --llama-bin)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      LLAMA_SERVER_BIN="$2"
      shift 2
      ;;
    --llama-bin=*)
      LLAMA_SERVER_BIN="${1#*=}"
      shift
      ;;
    --weightsentry-bin)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      WEIGHTSENTRY_BIN="$2"
      shift 2
      ;;
    --weightsentry-bin=*)
      WEIGHTSENTRY_BIN="${1#*=}"
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --)
      shift
      FORWARD_ARGS+=("$@")
      break
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$TEMPLATE_FAMILY" ]]; then
  echo "❌ [llama-server-pinned] --template-family is required (fail-closed)" >&2
  usage
  exit 2
fi

# Block caller attempts to smuggle unverified chat-template, Jinja-disable, KV-override, or '--' flags
for arg in "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}"; do
  case "$arg" in
    --chat-template|--chat-template=*|--chat-template-file|--chat-template-file=*|--chat-template-kwargs|--chat-template-kwargs=*|--no-jinja|--no-jinja=*|--override-kv|--override-kv=*|-okv|-okv=*|--)
      echo "❌ [llama-server-pinned] Refusing caller override '$arg'; template is pinned via --template-family" >&2
      exit 2
      ;;
  esac
done

if ! command -v "$WEIGHTSENTRY_BIN" >/dev/null 2>&1; then
  echo "❌ [llama-server-pinned] weightsentry CLI not found or not executable: $WEIGHTSENTRY_BIN" >&2
  exit 2
fi

PINNED_TEMPLATE_PATH="$("$WEIGHTSENTRY_BIN" verify-pin \
  --family "$TEMPLATE_FAMILY" \
  --trusted-dir "$TRUSTED_DIR" \
  --resolve-llama-template)"

if [[ -z "$PINNED_TEMPLATE_PATH" || "$PINNED_TEMPLATE_PATH" == *$'\n'* || -L "$PINNED_TEMPLATE_PATH" || ! -f "$PINNED_TEMPLATE_PATH" ]]; then
  echo "❌ [llama-server-pinned] Failed to resolve verified non-symlink template file for family '$TEMPLATE_FAMILY'" >&2
  exit 2
fi

if [[ "$CHECK_ONLY" == "1" ]]; then
  echo "✅ [llama-server-pinned] CHECK-ONLY PASS: family=$TEMPLATE_FAMILY template=$PINNED_TEMPLATE_PATH bin=$LLAMA_SERVER_BIN"
  exit 0
fi

if ! command -v "$LLAMA_SERVER_BIN" >/dev/null 2>&1; then
  echo "❌ [llama-server-pinned] llama-server binary not found or not executable: $LLAMA_SERVER_BIN" >&2
  exit 2
fi

exec "$LLAMA_SERVER_BIN" \
  "${FORWARD_ARGS[@]+"${FORWARD_ARGS[@]}"}" \
  --jinja \
  --chat-template-file "$PINNED_TEMPLATE_PATH"
