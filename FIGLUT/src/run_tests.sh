#!/usr/bin/env bash
# Run from anywhere. All generated files go in a private, per-run Linux directory.
set -Eeuo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1
mode=${1:-default}
case "$mode" in default|--quick|--benchmark|--full-f) ;; *)
    echo "usage: $0 [--quick|--benchmark|--full-f]" >&2; exit 2;; esac
for tool in python3 iverilog vvp verilator; do
    command -v "$tool" >/dev/null || { echo "missing tool: $tool" >&2; exit 2; }
done
build=$(mktemp -d "${TMPDIR:-/tmp}/figlut-rtl.XXXXXXXX")
trap 'code=$?; if (( code != 0 )); then echo "FAIL (exit $code); logs and vectors: $build" >&2; elif [[ ${KEEP_BUILD:-0} == 1 ]]; then echo "Saved logs: $build"; else rm -rf -- "$build"; fi' EXIT
printf '%s; %s\n' "$(iverilog -V 2>/dev/null | sed -n '1p')" "$(verilator --version)"
rtl=(rtl/figlut_math_pkg.sv)
for file in rtl/*.sv; do [[ "$file" == "${rtl[0]}" ]] || rtl+=("$file"); done
run_top() {
    local name=$1 kind=$2 rows=$3 cols=$4 lanes=$5 slices=$6 tokens=$7
    shift 7
    local int_mode=0 binary="$build/top-$name" vec="$build/$name.vec"
    local -a gen_args=() sim_args=()
    [[ "$kind" == I ]] && int_mode=1
    if [[ ${1:-} == bench ]]; then gen_args+=(--benchmark); sim_args+=(+BENCH +CHECK_AFFINE); fi
    echo "=== $name: FIGLUT-$kind rows=$rows cols=$cols lanes=$lanes slices=$slices ==="
    python3 testbench/gen_top_vectors.py --rows "$rows" --cols "$cols" --lanes "$lanes" \
      --slices "$slices" --max-tokens "$tokens" --mode "$kind" --output "$vec" "${gen_args[@]}"
    local -a p=("-Ptb_figlut_top.MODE_I=$int_mode" "-Ptb_figlut_top.ROWS=$rows"
        "-Ptb_figlut_top.COLS=$cols" "-Ptb_figlut_top.LANES=$lanes"
        "-Ptb_figlut_top.SLICES=$slices" "-Ptb_figlut_top.MAX_TOKENS=$tokens")
    iverilog -g2012 -s tb_figlut_top "${p[@]}" -o "$binary" "${rtl[@]}" testbench/tb_figlut_top.sv
    vvp "$binary" "+VECTORS=$vec" "${sim_args[@]}" | tee "$build/$name.log"
    grep -q '^PASS ' "$build/$name.log" || { echo "missing PASS marker" >&2; return 1; }
}
if [[ "$mode" == --benchmark ]]; then
    run_top bench I 2 16 32 4 32 bench
else
    python3 figlut_ref.py
    # Run the primitive tests before the integration tests.
    bash testbench/run_units.sh "$build"
    for int_mode in 0 1; do
        verilator --lint-only --top-module figlut_top -GROWS=2 -GCOLS=2 -GLANES=3 \
            -GSLICES=2 -GMAX_TOKENS=3 -GMODE_I="$int_mode" "${rtl[@]}"
    done
    run_top small-F F 2 2 3 2 3
    run_top small-I I 2 2 3 2 3
    if [[ "$mode" != --quick ]]; then run_top paper-I I 2 16 32 4 32; fi
    if [[ "$mode" == --full-f ]]; then run_top paper-F F 2 16 32 4 32; fi
fi
echo 'ALL TESTS PASSED'
