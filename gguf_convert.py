"""llama.cpp convert_hf_to_gguf.py, with Rumble's tokenizer mapped to the `qwen2` pre-tokenizer.

Rumble-2-Flash trimmed the Qwen vocabulary, so llama.cpp does not know its tokenizer hash. Its pre-tokenizer
regex in tokenizer.json is the one llama.cpp uses for `qwen2` (checked by hand, src/llama-vocab.cpp).
usage: python -m gguf_convert <convert_hf_to_gguf.py arguments>   (LLAMA_CPP = llama.cpp checkout)
"""
import os
import runpy
import sys

root = os.environ.get("LLAMA_CPP", "/opt/llama.cpp")
sys.path[:0] = [root, root + "/gguf-py"]
from conversion import base  # noqa: E402

original = base.TextModel.get_vocab_base_pre


def patched(self, tokenizer):
    try:
        return original(self, tokenizer)
    except NotImplementedError:
        return "qwen2"


base.TextModel.get_vocab_base_pre = patched

# At this llama.cpp commit the Qwen3-ASR audio projector reads Omni's `thinker_config`; Qwen3-ASR checkpoints in the
# transformers layout (Rumble, Qwen/Qwen3-ASR-0.6B-hf) keep `audio_config` at the top level.
from conversion import qwen3vl  # noqa: E402

qwen3vl.Qwen3ASRMmprojModel.get_audio_config = lambda self: (
    self.global_config.get("thinker_config", self.global_config).get("audio_config"))
qwen3vl.Qwen3ASRMmprojModel.get_vision_config = lambda self: None
_filter = qwen3vl.Qwen3ASRMmprojModel.filter_tensors.__func__


def _filter_hf_layout(cls, item):
    name, gen = item
    # transformers layout -> original Qwen3-ASR names (the converter only knows thinker.audio_tower.*):
    # audio tower as is, projector linear_1/linear_2 = proj1/proj2 (mm.a.mlp.1/2).
    if name.startswith("model.audio_tower."):
        name = "thinker." + name[len("model."):]
    elif name.startswith("model.multi_modal_projector.linear_"):
        name = "thinker.audio_tower.proj" + name[len("model.multi_modal_projector.linear_"):]
    return _filter(cls, (name, gen))


qwen3vl.Qwen3ASRMmprojModel.filter_tensors = classmethod(_filter_hf_layout)

# The llama.cpp runtime needs qwen3vl rope sections, which only the original Qwen3-ASR config carries
# ([24, 20, 20]). Text and audio tokens get the same position on every section, so this is plain RoPE.
_params = qwen3vl.Qwen3ASRTextModel.set_gguf_parameters
_vocab = qwen3vl.Qwen3ASRTextModel.set_vocab
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf_template.jinja")


def _set_params(self):
    self.rope_parameters.setdefault("mrope_section", [24, 20, 20])
    _params(self)


def _set_vocab(self):
    # Rumble's own template (control tokens, `language`) in place of llama.cpp's generic Qwen3-ASR one.
    add = self.gguf_writer.add_chat_template
    self.gguf_writer.add_chat_template = lambda _: add(open(TEMPLATE, encoding="utf-8").read())
    try:
        _vocab(self)
    finally:
        self.gguf_writer.add_chat_template = add


qwen3vl.Qwen3ASRTextModel.set_gguf_parameters = _set_params
qwen3vl.Qwen3ASRTextModel.set_vocab = _set_vocab
sys.argv[0] = root + "/convert_hf_to_gguf.py"
runpy.run_path(sys.argv[0], run_name="__main__")
