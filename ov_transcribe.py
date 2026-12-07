"""Transcribe with the Rumble-2.2 OpenVINO graphs (conv_frontend, encoder, decoder; sherpa-onnx layout).

pip install openvino transformers torch librosa
python ov_transcribe.py recording.wav --model-dir Rumble-2.2-OpenVINO --language Welsh

Features, the prompt and detokenizing come from the Rumble processor files shipped next to the graphs.
The same loop also runs the ONNX graphs with onnxruntime (--engine onnx), which is how the two are compared.
"""
import argparse
from pathlib import Path

import numpy as np

EOS = {99562, 99564}


class Graphs:
    def __init__(self, root, engine="openvino", device="CPU"):
        root = Path(root)
        names = ("conv_frontend", "encoder", "decoder")
        if engine == "openvino":
            import openvino as ov
            core = ov.Core()
            self.nets = {n: core.compile_model(str(root / f"{n}.xml"), device) for n in names}
            self.run = lambda n, feeds: [v for v in self.nets[n](feeds).values()]
            self.cache_shape = [d.get_length() if d.is_static else 1 for d in
                                next(i.get_partial_shape() for i in self.nets["decoder"].inputs
                                     if "cache_key_0" in i.get_names())]
            self.layers = sum(any(n.startswith("cache_key_") for n in i.get_names()) for i in self.nets["decoder"].inputs)
        else:
            import onnxruntime as ort
            self.nets = {n: ort.InferenceSession(str(root / f"{n}.onnx"), providers=["CPUExecutionProvider"])
                         for n in names}
            self.run = lambda n, feeds: self.nets[n].run(None, feeds)
            inputs = self.nets["decoder"].get_inputs()
            self.cache_shape = next(i.shape for i in inputs if i.name == "cache_key_0")
            self.layers = sum(i.name.startswith("cache_key_") for i in inputs)


def prompt_inputs(processor, wave, language):
    conversation = [{"role": "user", "content": [{"type": "audio"}]}]
    text = processor.apply_chat_template(conversation, language=language, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], audio=[wave], sampling_rate=16000, return_tensors="pt")  # the processor only does pt
    return {k: v.numpy() for k, v in inputs.items()}


def transcribe(graphs, processor, wave, language=None, max_new_tokens=256, capacity=512):
    inputs = prompt_inputs(processor, wave, language)
    ids = inputs["input_ids"].astype(np.int64)
    features = inputs["input_features"][0]                        # (mel, frames)
    frames = int(inputs["input_features_mask"][0].sum())
    mel = np.ascontiguousarray(features[:, :frames].T[None], dtype=np.float32)
    conv = graphs.run("conv_frontend", {"input_features": mel})[0]
    audio_token = processor.tokenizer.convert_tokens_to_ids(processor.audio_token)
    n = int((ids == audio_token).sum())
    if n > conv.shape[1]:
        raise ValueError(f"prompt has {n} audio tokens, frontend gave {conv.shape[1]}")
    mask = np.zeros((1, conv.shape[1]), dtype=bool)
    mask[0, :n] = True
    audio = graphs.run("encoder", {"input_features": conv, "feature_attention_mask": mask})[0]
    layers, (_, _, kv_heads, head_dim) = graphs.layers, graphs.cache_shape
    cache = [np.zeros((1, capacity, kv_heads, head_dim), dtype=np.float32) for _ in range(2 * layers)]
    out, pos, step_ids = [], 0, ids
    for _ in range(max_new_tokens):
        s = step_ids.shape[1]
        if pos + s > capacity:
            break
        feeds = {"input_ids": step_ids, "audio_features": audio,
                 "attention_mask": np.ones((1, s), dtype=np.int64),
                 "cache_position": np.arange(pos, pos + s, dtype=np.int64)}
        for i in range(layers):
            feeds[f"cache_key_{i}"], feeds[f"cache_value_{i}"] = cache[2 * i], cache[2 * i + 1]
        logits, *deltas = graphs.run("decoder", feeds)
        for c, d in zip(cache, deltas):
            c[:, pos:pos + s] = d
        pos += s
        token = int(logits[0, -1].argmax())
        if token in EOS:
            break
        out.append(token)
        step_ids = np.array([[token]], dtype=np.int64)
    return processor.decode([out], return_format="transcription_only")[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model-dir", default=".")
    parser.add_argument("--language", help="English language name, e.g. Welsh. Omit to detect.")
    parser.add_argument("--engine", choices=["openvino", "onnx"], default="openvino")
    parser.add_argument("--device", default="CPU", help="OpenVINO device: CPU, GPU or NPU")
    args = parser.parse_args()
    import librosa
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model_dir)
    wave, _ = librosa.load(args.audio, sr=16000, mono=True)
    print(transcribe(Graphs(args.model_dir, args.engine, args.device), processor, wave, args.language))


if __name__ == "__main__":
    main()
