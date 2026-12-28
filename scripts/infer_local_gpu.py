"""RTX 4070 (8 GB VRAM) ve GPU ortamlari icin Qwen3-TTS Turkce + Uzay cikarim betigi."""
from __future__ import annotations

import argparse
from pathlib import Path

from normalize_for_tts import prepare_for_tts


def synthesize(
    model_path: str,
    text: str,
    ref_audio: Path,
    ref_text: str,
    out_wav: Path,
    lora_adapter: Path | None = None,
    apply_suggest: bool = False,
    skip_normalize: bool = False,
) -> Path:
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    spoken = text if skip_normalize else prepare_for_tts(text, apply_suggest=apply_suggest)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    try:
        model = Qwen3TTSModel.from_pretrained(
            model_path,
            device_map=device,
            dtype=dtype,
            attn_implementation="sdpa",
        )
    except TypeError:
        model = Qwen3TTSModel.from_pretrained(model_path, device_map=device, dtype=dtype)

    if lora_adapter and lora_adapter.exists():
        from peft import PeftModel

        if hasattr(model, "model") and hasattr(model.model, "talker"):
            model.model.talker = PeftModel.from_pretrained(model.model.talker, str(lora_adapter))
        else:
            model = PeftModel.from_pretrained(model, str(lora_adapter))

    import inspect
    kw: dict = {"text": spoken, "language": "Auto", "ref_audio": str(ref_audio), "ref_text": ref_text}
    sig_params = inspect.signature(model.generate_voice_clone).parameters
    if "x_vector_only_mode" in sig_params:
        kw["x_vector_only_mode"] = True
    if "non_streaming_mode" in sig_params:
        kw["non_streaming_mode"] = True
    wavs, sr = model.generate_voice_clone(**kw)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wavs[0], sr)
    return out_wav


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-TTS Turkce yerel GPU sentez")
    parser.add_argument("--model", default="erkamk/qwen3-0.6b-tr")
    parser.add_argument("--lora", type=Path, default=None)
    parser.add_argument("--ref-audio", type=Path, required=True)
    parser.add_argument("--ref-text", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--out", type=Path, default=Path("out.wav"))
    parser.add_argument("--apply-suggest", action="store_true")
    parser.add_argument("--skip-normalize", action="store_true")
    args = parser.parse_args()
    out = synthesize(
        model_path=args.model,
        text=args.text,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        out_wav=args.out,
        lora_adapter=args.lora,
        apply_suggest=args.apply_suggest,
        skip_normalize=args.skip_normalize,
    )
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
