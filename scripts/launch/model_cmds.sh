# Model & runtime command handlers for Clara's Soul (`diagnostics`, `chat`, `daemon`).
# Sourced by launch.sh.

cmd_diagnostics() {
  local parsed=()
  local has_model_dir=0
  local has_llm_dir=0
  local has_draft_dir=0
  local arg="" val=""

  while [[ $# -gt 0 ]]; do
    arg="$1"
    case "$arg" in
      --model-dir)
        [[ $# -ge 2 ]] || die_usage "--model-dir requires a path"
        require_opt_value "--model-dir" "$2"
        has_model_dir=1
        parsed+=(--model-dir "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --model-dir=*)
        val="${arg#--model-dir=}"
        require_opt_value "--model-dir" "$val"
        has_model_dir=1
        parsed+=(--model-dir "$(resolve_caller_path "$val")")
        shift
        ;;
      --llm-dir|--hf-model-dir)
        [[ $# -ge 2 ]] || die_usage "$arg requires a directory path"
        require_opt_value "$arg" "$2"
        has_llm_dir=1
        parsed+=(--llm-dir "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --llm-dir=*|--hf-model-dir=*)
        val="${arg#*=}"
        require_opt_value "${arg%%=*}" "$val"
        has_llm_dir=1
        parsed+=(--llm-dir "$(resolve_caller_path "$val")")
        shift
        ;;
      --draft-dir|--draft-model-dir)
        [[ $# -ge 2 ]] || die_usage "$arg requires a directory path"
        require_opt_value "$arg" "$2"
        has_draft_dir=1
        parsed+=(--draft-dir "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --draft-dir=*|--draft-model-dir=*)
        val="${arg#*=}"
        require_opt_value "${arg%%=*}" "$val"
        has_draft_dir=1
        parsed+=(--draft-dir "$(resolve_caller_path "$val")")
        shift
        ;;
      *)
        parsed+=("$arg")
        shift
        ;;
    esac
  done

  local env_val=""
  if [[ "$has_model_dir" -eq 0 ]]; then
    env_val="$(trim_ws "${CLARA_MODEL_DIR:-}")"
    if [[ -n "$env_val" ]]; then
      parsed+=(--model-dir "$(resolve_caller_path "$env_val")")
    fi
  fi
  if [[ "$has_llm_dir" -eq 0 ]]; then
    env_val="$(trim_ws "${CLARA_LLM_DIR:-}")"
    if [[ -n "$env_val" ]]; then
      parsed+=(--llm-dir "$env_val")
    fi
  fi
  if [[ "$has_draft_dir" -eq 0 ]]; then
    env_val="$(trim_ws "${CLARA_DRAFT_MODEL_DIR:-}")"
    if [[ -n "$env_val" ]]; then
      parsed+=(--draft-dir "$env_val")
    fi
  fi

  run_clara_soul diagnostics ${parsed[@]+"${parsed[@]}"}
}

cmd_chat() {
  local parsed=()
  local has_base_url=0
  local has_model=0
  local has_stream=0
  local has_llm_dir=0
  local has_draft_dir=0
  local arg="" val=""

  while [[ $# -gt 0 ]]; do
    arg="$1"
    case "$arg" in
      --)
        parsed+=(--)
        shift
        while [[ $# -gt 0 ]]; do
          parsed+=("$1")
          shift
        done
        break
        ;;
      --stream)
        has_stream=1
        parsed+=(--stream)
        shift
        ;;
      --base-url)
        [[ $# -ge 2 ]] || die_usage "--base-url requires a URL"
        require_opt_value "--base-url" "$2"
        has_base_url=1
        parsed+=(--base-url "$2")
        shift 2
        ;;
      --base-url=*)
        val="${arg#--base-url=}"
        require_opt_value "--base-url" "$val"
        has_base_url=1
        parsed+=(--base-url "$val")
        shift
        ;;
      --model)
        [[ $# -ge 2 ]] || die_usage "--model requires a model name"
        require_opt_value "--model" "$2"
        has_model=1
        parsed+=(--model "$2")
        shift 2
        ;;
      --model=*)
        val="${arg#--model=}"
        require_opt_value "--model" "$val"
        has_model=1
        parsed+=(--model "$val")
        shift
        ;;
      --llm-dir|--hf-model-dir)
        [[ $# -ge 2 ]] || die_usage "$arg requires a directory path"
        require_opt_value "$arg" "$2"
        has_llm_dir=1
        parsed+=(--llm-dir "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --llm-dir=*|--hf-model-dir=*)
        val="${arg#*=}"
        require_opt_value "${arg%%=*}" "$val"
        has_llm_dir=1
        parsed+=(--llm-dir "$(resolve_caller_path "$val")")
        shift
        ;;
      --draft-dir|--draft-model-dir)
        [[ $# -ge 2 ]] || die_usage "$arg requires a directory path"
        require_opt_value "$arg" "$2"
        has_draft_dir=1
        parsed+=(--draft-dir "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --draft-dir=*|--draft-model-dir=*)
        val="${arg#*=}"
        require_opt_value "${arg%%=*}" "$val"
        has_draft_dir=1
        parsed+=(--draft-dir "$(resolve_caller_path "$val")")
        shift
        ;;
      --max-tokens)
        [[ $# -ge 2 ]] || die_usage "--max-tokens requires a positive integer"
        require_opt_value "--max-tokens" "$2"
        parsed+=(--max-tokens "$2")
        shift 2
        ;;
      --max-tokens=*)
        val="${arg#--max-tokens=}"
        require_opt_value "--max-tokens" "$val"
        parsed+=(--max-tokens "$val")
        shift
        ;;
      --library-dir)
        [[ $# -ge 2 ]] || die_usage "--library-dir requires a path"
        require_opt_value "--library-dir" "$2"
        parsed+=(--library-dir "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --library-dir=*)
        val="${arg#--library-dir=}"
        require_opt_value "--library-dir" "$val"
        parsed+=(--library-dir "$(resolve_caller_path "$val")")
        shift
        ;;
      *)
        parsed+=("$arg")
        shift
        ;;
    esac
  done

  local defaults=()
  if [[ "$has_stream" -eq 0 ]]; then
    case "${CLARA_STREAM:-}" in
      1|true|TRUE|yes|YES)
        defaults+=(--stream)
        ;;
    esac
  fi
  local env_base_url env_model env_llm_dir env_draft_dir
  env_base_url="$(trim_ws "${CLARA_BASE_URL:-}")"
  env_model="$(trim_ws "${CLARA_MODEL:-}")"
  env_llm_dir="$(trim_ws "${CLARA_LLM_DIR:-}")"
  env_draft_dir="$(trim_ws "${CLARA_DRAFT_MODEL_DIR:-}")"
  if [[ "$has_base_url" -eq 0 && "$has_llm_dir" -eq 0 && -n "$env_base_url" ]]; then
    defaults+=(--base-url "$env_base_url")
  fi
  if [[ "$has_model" -eq 0 && "$has_llm_dir" -eq 0 && -n "$env_model" ]]; then
    defaults+=(--model "$env_model")
  fi
  if [[ "$has_llm_dir" -eq 0 && "$has_base_url" -eq 0 && -z "$env_base_url" && -n "$env_llm_dir" ]]; then
    defaults+=(--llm-dir "$env_llm_dir")
  fi
  if [[ "$has_draft_dir" -eq 0 && "$has_base_url" -eq 0 && -z "$env_base_url" && -n "$env_draft_dir" ]]; then
    defaults+=(--draft-dir "$env_draft_dir")
  fi

  run_clara_soul chat ${defaults[@]+"${defaults[@]}"} ${parsed[@]+"${parsed[@]}"}
}

cmd_daemon() {
  local parsed=()
  local arg="" val=""

  while [[ $# -gt 0 ]]; do
    arg="$1"
    case "$arg" in
      --library-dir)
        [[ $# -ge 2 ]] || die_usage "--library-dir requires a path"
        require_opt_value "--library-dir" "$2"
        parsed+=(--library-dir "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --library-dir=*)
        val="${arg#--library-dir=}"
        require_opt_value "--library-dir" "$val"
        parsed+=(--library-dir "$(resolve_caller_path "$val")")
        shift
        ;;
      --seconds)
        [[ $# -ge 2 ]] || die_usage "--seconds requires an integer"
        require_opt_value "--seconds" "$2"
        parsed+=(--seconds "$2")
        shift 2
        ;;
      --seconds=*)
        val="${arg#--seconds=}"
        require_opt_value "--seconds" "$val"
        parsed+=(--seconds "$val")
        shift
        ;;
      *)
        parsed+=("$arg")
        shift
        ;;
    esac
  done

  run_clara_soul daemon ${parsed[@]+"${parsed[@]}"}
}
