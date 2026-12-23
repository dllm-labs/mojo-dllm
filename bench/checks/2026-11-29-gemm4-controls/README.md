# Q4_K staging controls

Run on Linux with a Mojo 1.1.0 environment, CUDA tools that support sm_120a,
and the LLaDA-8B-Instruct.Q4_K_M.gguf file. The integer controls produce
different outputs. Their timings describe the cost of changing the work.

## Forward-weighted GEMM

From a checkout containing this directory, set `MODEL` to the GGUF path.
This builds each kernel from the indicated upstream revision. The Blackwell
dispatch on main selects BN=64 for 4096x4096 at 148 tokens on the 156-SM
RTX 6000D. The earlier revision selects BN=80.

```bash
set -eu
controls="$PWD/bench/checks/2026-11-29-gemm4-controls"
repo="$PWD"
work=$(mktemp -d)
cd "$work"
old=5640eaa7eef0cf0d54ee2d9053489f5ae8a00cd2
current=7676d1625c94e28e6c6a3807839a356bfbd9802e
git -C "$repo" fetch origin refs/pull/50/head
for v in A B C D CV DV historical E mainA mainB; do
    rev=$old
    case "$v" in main*) rev=$current ;; esac
    mkdir "$v"
    git -C "$repo" archive "$rev" src bench/bench_gpu_gemm.mojo | tar xf - -C "$v"
    (
        cd "$v"
        case "$v" in
            B|E|mainB) git apply "$controls/staging-only.patch" ;;
            C) git apply "$controls/epilogue.patch" ;;
            D) git apply "$controls/Dmatched.patch" ;;
            CV) git apply "$controls/Ckeep.patch" ;;
            DV) git apply "$controls/Dkeep.patch" ;;
            historical) git apply "$controls/nostage-intacc.patch" ;;
        esac
        if [ "$v" = E ]; then git apply "$controls/onebar.patch"; fi
        mojo build -Werror --target-accelerator sm_120 -I src bench/bench_gpu_gemm.mojo -o gemm
    )
done
for order in 'A B D C' 'B C A D' 'C D B A' 'D A C B'; do
    for v in $order; do "$v/gemm" "$MODEL" 148 30; done
done
for r in 1 2 3; do for v in mainA mainB; do "$v/gemm" "$MODEL" 148 30; done; done
```

Repeat the four orders with CV and DV in place of C and D for the volatile
sensitivity check. In those two builds the unconsumed header and scale stores
are marked volatile. See `samples.jsonl` for every per-shape observation.
`matched` and `volatile` use the four orders above. `extra_and_main` contains
an earlier four-round comparison with the historical D (omits unused scales)
and three rounds on main. Each process warmed every shape for at least 0.5 s.
The JSON report gives the per-forward multiplicity of each shape.

## The 4096x4096 control

From the same temporary directory, keep the original harness's `time_shape`
and replace its main function for the host-synchronized test.

```bash
sed '/^def main() raises:/,$d' A/bench/bench_gpu_gemm.mojo > square.mojo
cat >>square.mojo <<'MOJO'
def main() raises:
    var ctx = DeviceContext()
    print(time_shape(ctx, 4096, 4096, GGML_Q4_K, 148, 301))
MOJO
for v in A B E; do
    mojo build -Werror --target-accelerator sm_120 -I "$v/src" square.mojo -o "square-$v"
done
for order in 'A B E' 'B E A' 'E A B' 'E B A' 'B A E' 'A E B'; do
    for v in $order; do "./square-$v"; done
done
```

For the device-only control, use ptxas 12.9.86 and the CUDA driver. The
script identifies BN from the four static shared-memory arrays in the PTX,
loads each cubin, and queries its theoretical occupancy. Each measurement
follows at least 500 ms of device-timed warmup on that kernel. Eight rounds
alternate forward and reverse order. The JSON includes every observation
and both order-specific medians. Compare the default assembler schedule with
its register usage level set to 10. The loop counts in the report come from the SASS
between the longest backward branch's destination and the branch itself.

```bash
for pair in A:base B:nostage E:onebar; do
    v=${pair%:*}
    out="$PWD/asm-${pair#*:}"
    mkdir -p "$out"
    (cd "$v" && mojo build --target-accelerator sm_120 --emit asm -I src bench/bench_gpu_gemm.mojo -o "$out/bench.s")
    for f in "$out"/*q4k*.ptx; do
        ptxas -v -arch=sm_120a "$f" -o "${f%.ptx}.cubin"
        cuobjdump -sass "${f%.ptx}.cubin" > "$f.sass"
        ptxas -v --register-usage-level=10 -arch=sm_120a "$f" -o "${f%.ptx}.aggr.cubin"
    done
done
python3 "$controls/square_events.py"
```

To reproduce the main dispatch resource measurements with the same CUDA
driver, build the two main cubin sets and query both tiles used by the harness.

```bash
for v in mainA mainB; do
    out="$PWD/asm-$v"
    mkdir -p "$out"
    (cd "$v" && mojo build --target-accelerator sm_120 --emit asm -I src bench/bench_gpu_gemm.mojo -o "$out/bench.s")
    for f in "$out"/*q4k*.ptx; do
        ptxas -v -arch=sm_120a "$f" -o "${f%.ptx}.cubin"
    done
done
PYTHONPATH="$controls" python3 - <<'PY'
from pathlib import Path
from square_events import c, call, out, tile_info

call("cuInit", 0)
device = out("cuDeviceGet", c.c_int, 0)
context = out("cuDevicePrimaryCtxRetain", c.c_void_p, device)
call("cuCtxSetCurrent", context)
for folder in ("asm-mainA", "asm-mainB"):
    for path in sorted(Path(folder).glob("*q4k*.ptx")):
        bn, symbol = tile_info(path)
        module = out("cuModuleLoad", c.c_void_p, bytes(path.with_suffix(".cubin")))
        kernel = out("cuModuleGetFunction", c.c_void_p, module, symbol)
        regs = out("cuFuncGetAttribute", c.c_int, 4, kernel)
        blocks = out("cuOccupancyMaxActiveBlocksPerMultiprocessor", c.c_int,
                     kernel, 256, c.c_size_t(0))
        print(folder, bn, regs.value, blocks.value)
PY
```

For offline Ampere register counts, emit assembly with
`--target-accelerator sm_86` and assemble the resulting PTX with
`ptxas -v -arch=sm_86`. The RTX 3050 runtime measurement remains open.
