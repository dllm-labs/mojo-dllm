#!/usr/bin/env python3
"""Exercise a real multi-turn process with the tiny LLaDA tokenizer and weights."""

import json
import subprocess
import sys

MODEL = "tests/fixtures/tiny-llada-chat.gguf"
FLAGS = ["--model", MODEL, "--max-tokens", "8", "--steps", "4", "--block-length", "4", "--threads", "2"]


def invoke(binary, command, lines, *args, status=0):
    result = subprocess.run(
        [binary, command, *FLAGS, *args], input=lines, text=True, encoding="utf-8",
        capture_output=True, timeout=120,
    )
    assert result.returncode == status, (result.returncode, result.stderr)
    return result


def turns(binary, lines, *args):
    result = invoke(binary, "chat", lines, "--json", *args)
    return [json.loads(line) for line in result.stdout.splitlines()], result.stderr


def main(binary):
    rows, err = turns(binary, "hello\nagain\n/clear\nthird\n", "--context", "256")
    assert [r["turn"] for r in rows] == [1, 2, 3], err
    first, second, third = rows
    answer = first["stored_answer"]
    assert answer.strip() and answer == first["text"], "missing or uncut answer"
    assert second["prompt_text"] == (
        first["prompt_text"] + answer.strip() + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        "again<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    ), "history must contain only the decoded answer"
    assert "hello" in second["prompt_text"] and answer.strip() in second["prompt_text"]
    assert "hello" not in third["prompt_text"] and answer.strip() not in third["prompt_text"]
    single = json.loads(invoke(binary, "run", "", "--prompt", "hello", "--json").stdout)
    assert single.keys() <= first.keys() and single["tokens"] == first["tokens"]
    rows, err = turns(binary, "X" * 100 + "\nhi", "--context", "32")
    assert "prompt 120" in err and "--max-tokens 8" in err and "32" in err, err
    assert len(rows) == 1 and rows[0]["turn"] == 1, "overflow poisoned history"
    rows, err = turns(binary, "\n/help\n/other\nHi\r\n/clear\nHi\n/exit\nignored\n",
                      "--system", "Be brief.", "--temperature", "2.0", "--seed", "13")
    assert "/clear" in err and "/other" in err and len(rows) == 2
    assert "Be brief." in rows[1]["prompt_text"] == rows[0]["prompt_text"], "lost system"
    assert rows[0]["tokens"] != rows[1]["tokens"], "seed did not advance"
    # The raw-prompt path inserts BOS for this fixture. Supply the rest of the template.
    for seed, row in enumerate(rows, 13):
        expected = json.loads(invoke(binary, "run", "", "--prompt", row["prompt_text"].removeprefix("<|startoftext|>"), "--no-chat",
                                     "--json", "--temperature", "2.0", "--seed", str(seed)).stdout)
        assert expected["tokens"] == row["tokens"], "wrong turn seed"
    plain = invoke(binary, "chat", "hello\n/exit\n")
    assert plain.stdout == answer + "\n\n" and "> " in plain.stderr
    for args in (["--context", "0"], ["--context", "bad"], ["--prompt", "ignored"], ["--no-chat"]):
        assert not invoke(binary, "chat", "", *args, status=2).stdout
    print("chat: history, clear, overflow, seeds, pipes and commands passed")


if __name__ == "__main__":
    main(sys.argv[1])
