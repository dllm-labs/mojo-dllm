from std.testing import assert_equal, assert_raises, TestSuite
from mojo_dllm.tokenizer.chat import History, render_chat


def test_llada_history() raises:
    var h = History()
    h.record(" Hi ", " Hello ")
    assert_equal(
        h.prompt("llada", "Bye"),
        (
            "<|startoftext|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\nHello<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        ),
    )


def test_dream_preserves_content() raises:
    var h = History()
    h.record(" Hi ", " Hello\n")
    assert_equal(
        h.prompt("dream", "Bye"),
        (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n Hi <|im_end|>\n<|im_start|>assistant\n"
            " Hello\n<|im_end|>\n"
            "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"
        ),
    )


def test_clear_keeps_system() raises:
    var h = History("Be brief.")
    h.record("Hi", "Hello")
    h.clear()
    assert_equal(
        h.prompt("dream", "Bye"),
        (
            "<|im_start|>system\nBe brief.<|im_end|>\n"
            "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"
        ),
    )
    assert_equal(
        h.prompt("llada", "Bye"),
        (
            "<|startoftext|><|start_header_id|>system<|end_header_id|>\n\nBe"
            " brief.<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        ),
    )


def test_no_guessed_template() raises:
    with assert_raises(contains="no chat template"):
        _ = render_chat("other", [("user", "text")])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
