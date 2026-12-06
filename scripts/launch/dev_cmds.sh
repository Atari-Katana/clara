# Development, standalone Dreadnought, download, build, and test commands.
# Sourced by launch.sh.

cmd_dreadnought() {
  local feature_flag="--all-features"
  if [[ "${1:-}" == "--baseline" ]]; then
    feature_flag="--no-default-features"
    shift
  fi
  if [[ "${1:-}" == "--" ]]; then
    shift
  fi

  local parsed=()
  local arg="" val=""
  while [[ $# -gt 0 ]]; do
    arg="$1"
    case "$arg" in
      --model-dir|--draft-dir)
        [[ $# -ge 2 ]] || die_usage "$arg requires a directory path"
        require_opt_value "$arg" "$2"
        parsed+=("$arg" "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --model-dir=*|--draft-dir=*)
        val="${arg#*=}"
        require_opt_value "${arg%%=*}" "$val"
        parsed+=("${arg%%=*}" "$(resolve_caller_path "$val")")
        shift
        ;;
      --prompt|--max-tokens)
        [[ $# -ge 2 ]] || die_usage "$arg requires a value"
        require_opt_value "$arg" "$2"
        parsed+=("$arg" "$2")
        shift 2
        ;;
      --prompt=*|--max-tokens=*)
        val="${arg#*=}"
        require_opt_value "${arg%%=*}" "$val"
        parsed+=("${arg%%=*}" "$val")
        shift
        ;;
      *)
        parsed+=("$arg")
        shift
        ;;
    esac
  done

  if [[ ${#parsed[@]} -gt 0 ]]; then
    run_cargo_exec run -p dreadnought "$feature_flag" -- "${parsed[@]}"
  else
    run_cargo_exec run -p dreadnought "$feature_flag"
  fi
}

cmd_download() {
  local parsed=()
  local has_target_dir=0
  local arg="" val=""

  while [[ $# -gt 0 ]]; do
    arg="$1"
    case "$arg" in
      --target-dir)
        [[ $# -ge 2 ]] || die_usage "--target-dir requires a directory path"
        require_opt_value "--target-dir" "$2"
        has_target_dir=1
        parsed+=(--target-dir "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --target-dir=*)
        val="${arg#--target-dir=}"
        require_opt_value "--target-dir" "$val"
        has_target_dir=1
        parsed+=(--target-dir "$(resolve_caller_path "$val")")
        shift
        ;;
      --repo|--draft-repo)
        [[ $# -ge 2 ]] || die_usage "$arg requires a repo ID"
        require_opt_value "$arg" "$2"
        parsed+=("$arg" "$2")
        shift 2
        ;;
      --repo=*|--draft-repo=*)
        val="${arg#*=}"
        require_opt_value "${arg%%=*}" "$val"
        parsed+=("${arg%%=*}" "$val")
        shift
        ;;
      --skip-draft)
        parsed+=(--skip-draft)
        shift
        ;;
      -*)
        die_usage "unknown download option '$arg'"
        ;;
      *)
        if [[ "$has_target_dir" -eq 0 ]]; then
          require_opt_value "target directory" "$arg"
          has_target_dir=1
          parsed+=(--target-dir "$(resolve_caller_path "$arg")")
          shift
        else
          die_usage "unexpected download argument '$arg'"
        fi
        ;;
    esac
  done

  if [[ "$has_target_dir" -eq 0 ]]; then
    [[ -n "${HOME:-}" ]] || die "HOME is not set; pass a target directory explicitly"
    parsed+=(--target-dir "${HOME%/}/models")
  fi

  EFFECTIVE_PROFILE="${PROFILE:-release}"
  run_clara_soul download ${parsed[@]+"${parsed[@]}"}
}

cmd_gui() {
  local -a forward=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --config-dir|--db-path|--library-dir|--llm-dir|--hf-model-dir|--draft-dir|--draft-model-dir|--profile-out)
        require_opt_value "$1" "${2:-}"
        forward+=("$1" "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --profile-out=*)
        local raw="${1#--profile-out=}"
        require_opt_value "--profile-out" "$raw"
        forward+=("--profile-out=$(resolve_caller_path "$raw")")
        shift
        ;;
      *)
        forward+=("$1")
        shift
        ;;
    esac
  done

  EFFECTIVE_PROFILE="${PROFILE:-release}"
  local -a cuda_args=()
  mapfile -t cuda_args < <(cuda_feature_args)
  run_cargo_exec run -p clara-gui ${cuda_args[@]+"${cuda_args[@]}"} -- ${forward[@]+"${forward[@]}"}
}

cmd_build() {
  local build_all=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --all)
        build_all=1
        shift
        ;;
      *)
        die_usage "unknown build option '$1'"
        ;;
    esac
  done

  local -a cuda_args=()
  mapfile -t cuda_args < <(cuda_feature_args)

  run_cargo build -p dreadnought --all-features
  if [[ "$build_all" -eq 1 ]]; then
    run_cargo build -p dreadnought --no-default-features
  fi
  run_cargo build -p clara-soul ${cuda_args[@]+"${cuda_args[@]}"}
  run_cargo build -p clara-gui ${cuda_args[@]+"${cuda_args[@]}"}
}

cmd_test() {
  local suite="all"
  if [[ $# -gt 0 ]]; then
    case "$1" in
      all|dreadnought|clara-soul|gui)
        suite="$1"
        shift
        ;;
      -*)
        ;;
      *)
        die_usage "unknown test suite '$1' (expected: all, dreadnought, clara-soul, or gui)"
        ;;
    esac
  fi

  if [[ "$suite" == "all" || "$suite" == "dreadnought" ]]; then
    run_cargo test -p dreadnought --no-default-features "$@"
    run_cargo test -p dreadnought --all-features "$@"
    run_cargo test -p dreadnought-core -p dreadnought-rotorquant -p dreadnought-spec "$@"
  fi
  if [[ "$suite" == "all" || "$suite" == "clara-soul" ]]; then
    run_cargo test -p clara-soul "$@"
    run_cargo test -p clara-soul --features test-utils "$@"
  fi
  if [[ "$suite" == "all" || "$suite" == "gui" ]]; then
    run_cargo test -p clara-gui "$@"
  fi
}

run_profile_workload() {
  local bin_path="$1"
  local out_dir="$2"
  local samples="$3"
  local workload="$4"
  local w_dir="$out_dir/$workload"
  local -a cmd=("$bin_path" "--profile-out" "$w_dir")
  local out_file=""

  case "$workload" in
    diagnostics)
      cmd+=("diagnostics")
      out_file="$w_dir/diagnostics.json"
      ;;
    bench)
      cmd+=("bench" "$samples")
      out_file="$w_dir/bench.json"
      ;;
    throughput)
      cmd+=("throughput" "$samples")
      out_file="$w_dir/throughput.json"
      ;;
    chat)
      cmd+=("chat" "--stream" "Hello Clara, summarize your current capabilities.")
      out_file="$w_dir/chat.txt"
      ;;
    *)
      die_usage "unknown profile workload '$workload'"
      ;;
  esac

  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf 'mkdir -p %q && ' "$w_dir"
    print_cmd "${cmd[@]}"
    return 0
  fi

  mkdir -p "$w_dir"
  "${cmd[@]}" > "$out_file"
  echo "Captured $workload -> $w_dir (summary.json, trace.json, $(basename "$out_file"))"
}

cmd_profile() {
  local out_dir=""
  local samples="30"
  local workload="all"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --out)
        require_opt_value "--out" "${2:-}"
        out_dir="$(resolve_caller_path "$2")"
        shift 2
        ;;
      --out=*)
        local raw="${1#--out=}"
        require_opt_value "--out" "$raw"
        out_dir="$(resolve_caller_path "$raw")"
        shift
        ;;
      --samples)
        require_opt_value "--samples" "${2:-}"
        samples="$(trim_ws "$2")"
        shift 2
        ;;
      --samples=*)
        local raw="${1#--samples=}"
        require_opt_value "--samples" "$raw"
        samples="$(trim_ws "$raw")"
        shift
        ;;
      all|diagnostics|bench|throughput|chat)
        workload="$1"
        shift
        ;;
      *)
        die_usage "unknown profile option '$1'"
        ;;
    esac
  done

  if [[ -z "$out_dir" ]]; then
    out_dir="$ROOT_DIR/target/clara-profiles/$(date +%Y%m%d-%H%M%S)"
  fi

  EFFECTIVE_PROFILE="${PROFILE:-profiling}"
  local bin_subdir="debug"
  case "$EFFECTIVE_PROFILE" in
    release) bin_subdir="release" ;;
    profiling) bin_subdir="profiling" ;;
  esac
  local bin_path="$ROOT_DIR/target/$bin_subdir/clara-soul"

  run_cargo build -p clara-soul --bin clara-soul

  local -a workloads=()
  if [[ "$workload" == "all" ]]; then
    workloads=(diagnostics bench throughput chat)
  else
    workloads=("$workload")
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf 'mkdir -p %q && %q profile-tools > %q\n' "$out_dir" "$bin_path" "$out_dir/host_tools.json"
  else
    mkdir -p "$out_dir"
    "$bin_path" profile-tools > "$out_dir/host_tools.json"
  fi

  local w=""
  for w in "${workloads[@]}"; do
    run_profile_workload "$bin_path" "$out_dir" "$samples" "$w"
  done
}
