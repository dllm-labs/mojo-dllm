"""Measure single-shape CUDA kernels with per-condition device warmup."""

import ctypes as c
import json
from pathlib import Path
import re
from statistics import median


N = K = 4096
T = 148
THREADS = 256
LAUNCHES = 301
WARMUP_MS = 500
cu = c.CDLL("libcuda.so.1")


def call(name, *args):
    rc = getattr(cu, name)(*args)
    if rc:
        raise RuntimeError(f"{name} failed with CUDA error {rc}")


def out(name, ctype, *args):
    value = ctype()
    call(name, c.byref(value), *args)
    return value


def tile_info(path):
    """Identify a Q4_K entry by its four statically sized shared arrays."""
    ptx = path.read_text()
    entries = re.findall(r"(?m)^\s*\.visible\s+\.entry\s+(\w+)", ptx)
    sizes = sorted(map(int, re.findall(
        r"(?m)^\s*\.shared\s+\.align\s+\d+\s+\.b8\s+[^\s;]+\[(\d+)\];", ptx
    )))
    for bn in (32, 64, 80):
        # Weight nibbles, weight headers, padded activations, activation scales.
        if len(entries) == 1 and sizes == sorted((18432, 2048, 272 * bn, 64 * bn)):
            return bn, entries[0].encode()
    raise ValueError(f"{path}: expected one Q4_K entry and four known shared "
                     f"arrays for BN 32, 64 or 80. Found {entries}, bytes {sizes}")


def allocate(size, byte):
    ptr = out("cuMemAlloc_v2", c.c_void_p, c.c_size_t(size))
    call("cuMemsetD8_v2", ptr, byte, c.c_size_t(size))
    return ptr


def load_kernels():
    entries = []
    for variant, folder in (("base", "asm-base"), ("staging_only", "asm-nostage"),
                            ("one_barrier", "asm-onebar")):
        tiles = {}
        for path in Path(folder).glob("*q4k*.ptx"):
            bn, symbol = tile_info(path)
            if bn in tiles:
                raise ValueError(f"{folder}: duplicate BN={bn}")
            tiles[bn] = path, symbol
        if set(tiles) != {32, 64, 80}:
            raise ValueError(f"{folder}: missing Q4_K tile, found {sorted(tiles)}")
        # Preserve the original experiment's order to test its forward/reverse split.
        for bn in (64, 80, 32):
            path, symbol = tiles[bn]
            for mode in (("default", "aggressive") if bn == 80 else ("default",)):
                suffix = ".cubin" if mode == "default" else ".aggr.cubin"
                module = out("cuModuleLoad", c.c_void_p, bytes(path.with_suffix(suffix)))
                kernel = out("cuModuleGetFunction", c.c_void_p, module, symbol)
                regs = out("cuFuncGetAttribute", c.c_int, 4, kernel).value
                blocks = out("cuOccupancyMaxActiveBlocksPerMultiprocessor",
                             c.c_int, kernel, THREADS, c.c_size_t(0)).value
                entries.append((kernel, dict(variant=variant, bn=bn, ptxas=mode,
                                             regs=regs, blocks_per_sm=blocks,
                                             us=[], warmup_ms=[])))
    return entries


def main():
    call("cuInit", 0)
    device = out("cuDeviceGet", c.c_int, 0)
    ctx = out("cuDevicePrimaryCtxRetain", c.c_void_p, device)
    call("cuCtxSetCurrent", ctx)
    sm_count = out("cuDeviceGetAttribute", c.c_int, 16, device).value
    args = [allocate(N * K // 256 * 144, 17), c.c_int(N), c.c_int(K),
            allocate(T * K, 43), allocate(T * K // 32 * 4, 63),
            allocate(T * K // 32 * 4, 62), c.c_int(T),
            allocate(T * N * 4, 0), c.c_int(N)]
    params = (c.c_void_p * len(args))(*(c.addressof(arg) for arg in args))
    start = out("cuEventCreate", c.c_void_p, 0)
    end = out("cuEventCreate", c.c_void_p, 0)

    def elapsed_ms(kernel, bn):
        call("cuEventRecord", start, None)
        for _ in range(LAUNCHES):
            call("cuLaunchKernel", kernel, (T + bn - 1) // bn, N // 128, 1,
                 THREADS, 1, 1, 0, None, params, None)
        call("cuEventRecord", end, None)
        call("cuEventSynchronize", end)
        return out("cuEventElapsedTime", c.c_float, start, end).value

    entries = load_kernels()
    orders = ["forward", "reverse"] * 4
    for order in orders:
        for kernel, row in entries if order == "forward" else reversed(entries):
            warmup = 0.0
            while warmup < WARMUP_MS:
                warmup += elapsed_ms(kernel, row["bn"])
            row["warmup_ms"].append(round(warmup, 3))
            row["us"].append(round(elapsed_ms(kernel, row["bn"]) * 1000 / LAUNCHES, 4))
    for _, row in entries:
        row["forward_median_us"] = median(row["us"][::2])
        row["reverse_median_us"] = median(row["us"][1::2])
    print(json.dumps(dict(sm_count=sm_count, calls_per_event_pair=LAUNCHES,
                          min_warmup_device_ms=WARMUP_MS, round_order=orders,
                          samples=[row for _, row in entries]), indent=2))


if __name__ == "__main__":
    main()
