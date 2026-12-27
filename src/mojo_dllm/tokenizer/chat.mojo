"""Chat templates for the two text generators."""

comptime Message = Tuple[String, String]


def render_chat(arch: String, messages: List[Message]) raises -> String:
    """Render the full conversation and leave an open assistant turn."""
    if arch == "llada":
        var text = String("<|startoftext|>")
        for msg in messages:
            text += "<|start_header_id|>" + msg[0] + "<|end_header_id|>\n\n"
            text += String(msg[1].strip()) + "<|eot_id|>"
        return text + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    if arch == "dream":
        var text = String("")
        if not len(messages) or messages[0][0] != "system":
            text += (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            )
        for msg in messages:
            text += "<|im_start|>" + msg[0] + "\n" + msg[1] + "<|im_end|>\n"
        return text + "<|im_start|>assistant\n"
    raise Error("no chat template for architecture '" + arch + "'")


struct History(Movable):
    """Commit only completed pairs. A refused prompt never enters history."""

    var messages: List[Message]

    def __init__(out self, system: String = ""):
        self.messages = List[Message]()
        if system.byte_length():
            self.messages.append(("system", system))

    def clear(mut self):
        while (
            len(self.messages)
            and self.messages[len(self.messages) - 1][0] != "system"
        ):
            _ = self.messages.pop()

    def record(mut self, question: String, answer: String):
        self.messages.append(("user", question))
        self.messages.append(("assistant", answer))

    def prompt(mut self, arch: String, question: String) raises -> String:
        self.messages.append(("user", question))
        try:
            return render_chat(arch, self.messages)
        finally:
            _ = self.messages.pop()
