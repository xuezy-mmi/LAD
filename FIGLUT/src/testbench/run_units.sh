#!/usr/bin/env bash
set -euo pipefail
build=$1
python3 testbench/gen_math_vectors.py "$build/math.vec"
iverilog -g2012 -s tb_math_ops -o "$build/math" rtl/figlut_math_pkg.sv testbench/tb_math_ops.sv
vvp "$build/math" "+VECTORS=$build/math.vec"
rtl=(rtl/figlut_math_pkg.sv)
for file in rtl/*.sv; do [[ "$file" == "${rtl[0]}" ]] || rtl+=("$file"); done
iverilog -g2012 -s tb_figlut_array -o "$build/array" "${rtl[@]}" testbench/tb_figlut_array.sv
vvp "$build/array"
