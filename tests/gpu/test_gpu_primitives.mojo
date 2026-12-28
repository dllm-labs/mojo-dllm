"""Mojo 1.1.0 primitives used to stage packed Q4_K tiles."""

from std.memory import unsafe_stack_allocation
from std.testing import TestSuite, assert_equal

from max.gpu import barrier, thread_idx
from max.gpu.compute.mma import ld_matrix
from max.gpu.host import DeviceContext, FuncAttribute
from max.gpu.memory import (
    async_copy,
    async_copy_commit_group,
    async_copy_wait_group,
    external_memory,
)
from mojo_dllm.gpu.kernels import dev_i32
from mojo_dllm.sys.mem import Bytes, I32Ptr

comptime WORDS_64K = 16384
comptime THREADS = 256
comptime SW = 68


def test_dynamic_shared_memory_64k_roundtrip() raises:
    def _dynamic_roundtrip(outp: I32Ptr):
        var tile = external_memory[Int32, address_space=.SHARED, alignment=16]()
        var thread = Int(thread_idx.x)
        for i in range(thread, WORDS_64K, THREADS):
            tile[unsafe_offset=i] = Int32(i + 1)
        barrier()
        for i in range(thread, WORDS_64K, THREADS):
            outp[unsafe_offset=i] = tile[unsafe_offset=(i + 1) % WORDS_64K]

    var ctx = DeviceContext()
    var outbuf = ctx.enqueue_create_buffer[DType.int32](WORDS_64K)
    ctx.enqueue_function[_dynamic_roundtrip](
        dev_i32(outbuf),
        grid_dim=1,
        block_dim=THREADS,
        shared_mem_bytes=4 * WORDS_64K,
        func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
            4 * WORDS_64K
        ),
    )
    var host = Bytes(4 * WORDS_64K)
    ctx.enqueue_copy(host.i32(), outbuf)
    ctx.synchronize()
    for i in range(WORDS_64K):
        assert_equal(
            host.i32()[unsafe_offset=i], Int32(1 + (i + 1) % WORDS_64K)
        )


def test_cp_async_16_byte_copy_matches_source() raises:
    def _copy_tile(src: I32Ptr, outp: I32Ptr, valid_words: Int32):
        var tile = unsafe_stack_allocation[
            THREADS * 4, Int32, alignment=16, address_space=.SHARED
        ]()
        var offset = 4 * Int(thread_idx.x)
        # Start nonzero so a predicated-off copy cannot pass the zero-fill check.
        comptime for w in range(4):
            tile[unsafe_offset=offset + w] = -1
        barrier()
        var n = max(0, min(4, Int(valid_words) - offset))
        var src_offset = offset if n else 0
        async_copy[size=16, fill=Int32(0)](
            src.unsafe_offset(src_offset).unsafe_address_space_cast[.GLOBAL](),
            tile.unsafe_offset(offset),
            Int32(4 * n),
        )
        async_copy_commit_group()
        async_copy_wait_group(0)
        comptime for w in range(4):
            outp[unsafe_offset=offset + w] = tile[unsafe_offset=offset + w]

    var ctx = DeviceContext()
    comptime words = THREADS * 4
    var source = Bytes(4 * words)
    var result = Bytes(4 * words)
    var src = ctx.enqueue_create_buffer[DType.int32](words)
    var dst = ctx.enqueue_create_buffer[DType.int32](words)
    for i in range(words):
        source.i32()[unsafe_offset=i] = Int32(17 * i + 3)
    ctx.enqueue_copy(src, source.i32())
    for tail in range(2):
        var valid = words - 6 * tail
        ctx.enqueue_function[_copy_tile](
            dev_i32(src),
            dev_i32(dst),
            Int32(valid),
            grid_dim=1,
            block_dim=THREADS,
        )
        ctx.enqueue_copy(result.i32(), dst)
        ctx.synchronize()
        for i in range(words):
            var want = source.i32()[unsafe_offset=i] if i < valid else Int32(0)
            assert_equal(result.i32()[unsafe_offset=i], want)


def test_ldmatrix_b_fragment_matches_scalar_loads() raises:
    def _load_fragments(outp: I32Ptr):
        var tile = unsafe_stack_allocation[
            16 * SW, Int32, alignment=16, address_space=.SHARED
        ]()
        var lane = Int(thread_idx.x)
        for i in range(lane, 16 * SW, 32):
            tile[unsafe_offset=i] = Int32(19 * i + 7)
        barrier()
        # Eight lanes supply the row addresses for each 8x8 b16 matrix.
        # Two matrices span 32 packed int8 activations for eight tokens.
        var row = lane % 8
        var col = 4 * ((lane // 8) % 2)
        var b2 = ld_matrix[simd_width=2](tile.unsafe_offset(row * SW + col))
        var b4 = ld_matrix[simd_width=4](
            tile.unsafe_offset((row + 8 * (lane // 16)) * SW + col)
        )
        comptime for w in range(2):
            outp[unsafe_offset=6 * lane + w] = b2[w]
        comptime for w in range(4):
            outp[unsafe_offset=6 * lane + 2 + w] = b4[w]

    var ctx = DeviceContext()
    var dst = ctx.enqueue_create_buffer[DType.int32](32 * 6)
    var result = Bytes(4 * 32 * 6)
    ctx.enqueue_function[_load_fragments](
        dev_i32(dst), grid_dim=1, block_dim=32
    )
    ctx.enqueue_copy(result.i32(), dst)
    ctx.synchronize()
    for lane in range(32):
        for i in range(6):
            var w = i if i < 2 else i - 2
            var bo = (8 * (w // 2) + lane // 4) * SW + lane % 4
            var word = bo + 4 * (w % 2)
            assert_equal(
                result.i32()[unsafe_offset=6 * lane + i], Int32(19 * word + 7)
            )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
