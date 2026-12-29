"""Production & smoke Talker LoRA SFT pipeline for Qwen3-TTS (10 Turkish speakers + AstroNews domain)."""
from __future__ import annotations

import argparse
import functools
import gc
import inspect
import json
import math
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from budget_guard import BudgetGuard  # noqa: E402
from eval_tts_quality import evaluate_directory  # noqa: E402
from normalize_for_tts import prepare_for_tts  # noqa: E402

DEFAULT_DICT = ROOT / "astro_lexicon" / "astronomy_tr_expanded.json"
DEFAULT_EVAL = ROOT / "astro_lexicon" / "eval_sentences_tr.json"


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _prepare_qwen_manifests(
    storage_root: Path,
    work_root: Path,
    synth_ratio_cap: float,
    smoke_only: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    qwen_data = work_root / "qwen_data"
    if not (qwen_data / "refs").exists():
        tgz = storage_root / "datasets" / "refs_and_qwen.tar.gz"
        assert tgz.exists(), f"Qwen veri arsivi eksik: {tgz}"
        qwen_data.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz, "r:gz") as tar:
            tar.extractall(qwen_data)

    manifests_dir = work_root / "manifests"
    train_p = manifests_dir / "qwen_train.jsonl"
    val_p = manifests_dir / "qwen_val.jsonl"

    if train_p.exists() and val_p.exists():
        real_train = _load_jsonl(train_p)
        val_rows = _load_jsonl(val_p)
    else:
        all_rows = _load_jsonl(qwen_data / "qwen3_train_raw.jsonl")
        by_spk: dict[str, list[dict[str, Any]]] = {}
        for r in all_rows:
            by_spk.setdefault(r["speaker"], []).append(r)
        real_train, val_rows = [], []
        rng = random.Random(42)
        for spk, rows in sorted(by_spk.items()):
            rows_c = list(rows)
            rng.shuffle(rows_c)
            n_val = max(2, min(15, int(round(len(rows_c) * 0.05))))
            val_rows.extend(rows_c[:n_val])
            real_train.extend(rows_c[n_val:])

    # Convert relative paths to absolute paths for Qwen3-TTS prepare_data.py
    def _absolutize(rec: dict[str, Any], is_synth: bool = False) -> dict[str, Any]:
        out = dict(rec)
        aud = Path(out["audio"])
        ref = Path(out["ref_audio"])
        out["audio"] = str(aud if aud.is_absolute() else (qwen_data / aud))
        out["ref_audio"] = str(ref if ref.is_absolute() else (qwen_data / ref))
        out["is_synthetic"] = is_synth
        return out

    train_abs = [_absolutize(r, is_synth=False) for r in real_train]
    val_abs = [_absolutize(r, is_synth=False) for r in val_rows]

    # Optionally include Stage 4B synthetic space slice (resampled 22.05k -> 24k!) up to synth_ratio_cap
    boost_dir = storage_root / "astronomy_boost_slice"
    boost_meta_p = boost_dir / "boost_manifest.jsonl"
    boost_csv_p = boost_dir / "metadata.csv"
    synth_abs: list[dict[str, Any]] = []
    if (boost_meta_p.exists() or boost_csv_p.exists()) and synth_ratio_cap > 0:
        max_synth = max(20, int(len(train_abs) * synth_ratio_cap))
        boost24_dir = work_root / "qwen_boost_24k"
        boost24_dir.mkdir(parents=True, exist_ok=True)
        raw_boost: list[tuple[str, str, str]] = []
        if boost_meta_p.exists():
            for rec in _load_jsonl(boost_meta_p):
                raw_boost.append((rec["rel"], rec["speaker"], rec["spoken_text"]))
        else:
            for line in boost_csv_p.read_text(encoding="utf-8").splitlines():
                if "|" in line:
                    rel, spk, txt = line.split("|", 2)
                    raw_boost.append((rel.strip(), spk.strip(), txt.strip()))

        for rel, spk, txt in raw_boost[:max_synth]:
            src_w = boost_dir / "wavs" / rel
            ref_w = qwen_data / "refs" / f"{spk}.wav"
            if not src_w.exists() or not ref_w.exists():
                continue
            dst_w = boost24_dir / rel
            if not dst_w.exists():
                dst_w.parent.mkdir(parents=True, exist_ok=True)
                y, sr = sf.read(str(src_w), dtype="float32")
                if int(sr) != 24000:
                    y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=int(sr), target_sr=24000)
                sf.write(str(dst_w), y, 24000)
            synth_abs.append({
                "audio": str(dst_w),
                "text": txt,
                "speaker": spk,
                "ref_audio": str(ref_w),
                "is_synthetic": True,
                "teacher_model": "erkamk/qwen3-0.6b-tr",
            })

    if smoke_only:
        # Ensure multi-speaker coverage in smoke subset
        train_smoke: list[dict[str, Any]] = []
        val_smoke: list[dict[str, Any]] = []
        by_spk_t: dict[str, list[dict[str, Any]]] = {}
        for r in train_abs:
            by_spk_t.setdefault(r["speaker"], []).append(r)
        for spk in sorted(by_spk_t)[:4]:
            train_smoke.extend(by_spk_t[spk][:3])
        if synth_abs:
            train_smoke.extend(synth_abs[:2])
        for spk in sorted({r["speaker"] for r in val_abs})[:4]:
            val_smoke.extend([r for r in val_abs if r["speaker"] == spk][:1])
        train_abs, val_abs = train_smoke, val_smoke
    else:
        train_abs = train_abs + synth_abs

    stats = {
        "real_train_clips": len(train_abs) - len(synth_abs if not smoke_only else [r for r in train_abs if r.get("is_synthetic")]),
        "synthetic_boost_clips": len([r for r in train_abs if r.get("is_synthetic")]),
        "val_clips": len(val_abs),
        "speakers_train": len({r["speaker"] for r in train_abs}),
        "speakers_val": len({r["speaker"] for r in val_abs}),
    }
    return train_abs, val_abs, stats


def _multi_ref_collate(batch: list[dict[str, Any]], base_collate: Any) -> dict[str, Any]:
    """Allow variable-length per-speaker ref_mel tensors without zero-padding distortion."""
    orig_refs = [b["ref_mel"] for b in batch]
    tmp_batch = [{**b, "ref_mel": b["ref_mel"][:, :1, :]} for b in batch]
    out = base_collate(tmp_batch)
    out["ref_mels"] = orig_refs[0] if len(orig_refs) == 1 else orig_refs
    return out


def _compute_step_loss(qmodel: Any, base_talker: Any, batch: dict[str, Any]) -> torch.Tensor:
    params_fn = getattr(qmodel, "parameters", None)
    first_param = next(iter(params_fn()), None) if callable(params_fn) else None
    dev = first_param.device if first_param is not None else batch["input_ids"].device
    mdtype = getattr(qmodel, "dtype", torch.float32)

    input_ids = batch["input_ids"].to(dev)
    codec_ids = batch["codec_ids"].to(dev)
    ref_mels_raw = batch["ref_mels"]
    text_embedding_mask = batch["text_embedding_mask"].to(dev)
    codec_embedding_mask = batch["codec_embedding_mask"].to(dev)
    attention_mask = batch["attention_mask"].to(dev)
    codec_0_labels = batch["codec_0_labels"].to(dev)
    codec_mask = batch["codec_mask"].to(dev)

    with torch.no_grad():
        if isinstance(ref_mels_raw, list):
            speaker_embedding = torch.cat(
                [qmodel.speaker_encoder(rm.to(dev, dtype=mdtype)).detach() for rm in ref_mels_raw],
                dim=0,
            )
        else:
            speaker_embedding = qmodel.speaker_encoder(ref_mels_raw.to(dev, dtype=mdtype)).detach()

    text_emb = base_talker.model.text_embedding(input_ids[:, :, 0])
    if getattr(base_talker, "text_projection", None) is not None:
        text_emb = base_talker.text_projection(text_emb)
    input_text_embedding = text_emb * text_embedding_mask
    input_codec_embedding = base_talker.model.codec_embedding(input_ids[:, :, 1]) * codec_embedding_mask
    input_codec_embedding[:, 6, :] = speaker_embedding.to(input_codec_embedding.dtype)
    input_embeddings = input_text_embedding + input_codec_embedding

    for i in range(1, 16):
        emb_i = base_talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
        input_embeddings = input_embeddings + emb_i * codec_mask.unsqueeze(-1)

    # Bypass talker.forward(labels=...) so ForCausalLMLoss does NOT double-shift labels[:, 1:].
    outputs = qmodel.talker(
        inputs_embeds=input_embeddings,
        attention_mask=attention_mask,
        output_hidden_states=True,
    )
    logits = outputs.logits.float()
    talker_loss = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.shape[-1]),
        codec_0_labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    hs_seq = outputs.hidden_states[0]
    hidden_states = hs_seq[-1] if isinstance(hs_seq, (tuple, list)) else hs_seq
    # Sub-talker predicts codebooks 1..15 at codec pos k using hidden state from pos k-1.
    talker_hidden_states = hidden_states[:, :-1, :][codec_mask[:, 1:]]
    talker_codec_ids = codec_ids[codec_mask]
    sub_logits, _ = base_talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)
    sub_talker_loss = F.cross_entropy(
        sub_logits.float().reshape(-1, sub_logits.shape[-1]),
        talker_codec_ids[:, 1:].reshape(-1),
    )
    return talker_loss + 0.3 * sub_talker_loss


def _extract_codes(qwen_repo: Path, rows: list[dict[str, Any]], in_p: Path, out_p: Path, force: bool = False) -> list[dict[str, Any]]:
    if not force and out_p.exists() and len(out_p.read_text(encoding="utf-8").splitlines()) == len(rows):
        return _load_jsonl(out_p)
    in_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    subprocess.check_call([
        sys.executable, str(qwen_repo / "finetuning" / "prepare_data.py"),
        "--device", "cuda:0",
        "--tokenizer_model_path", "Qwen/Qwen3-TTS-Tokenizer-12Hz",
        "--input_jsonl", str(in_p),
        "--output_jsonl", str(out_p),
    ])
    return _load_jsonl(out_p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-TTS 0.6B Talker LoRA SFT (10 speakers + Space)")
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--work-root", type=Path, default=Path("/content/work"))
    parser.add_argument("--base-model", default="erkamk/qwen3-0.6b-tr")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--synth-ratio-cap", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--run-cu-cap", type=float, default=18.0)
    parser.add_argument("--max-new-tokens", type=int, default=360)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--lora-dir", type=Path, default=None)
    parser.add_argument("--icl-mode", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-whisper", action="store_true")
    args = parser.parse_args()

    storage_root = args.storage_root or (
        Path("/content/drive/MyDrive/astrovoice-train")
        if Path("/content/drive/MyDrive").exists()
        else Path("/content/astrovoice_storage")
    )
    storage_root.mkdir(parents=True, exist_ok=True)
    run_tag = args.run_name.strip() or ("qwen3_smoke" if args.smoke_only else "qwen3_astro10_v2")
    guard = BudgetGuard(
        ledger_path=storage_root / "cu_ledger.json",
        run_name=run_tag,
        run_cu_cap=3.0 if args.smoke_only else args.run_cu_cap,
        monthly_hard_cap=160.0,
    )
    guard.start()

    qwen_repo = Path("/content/Qwen3-TTS")
    qwen_sha = (
        subprocess.run(["git", "-C", str(qwen_repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()[:12]
        if qwen_repo.exists()
        else "eval_only"
    )
    run_dir = storage_root / "runs" / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    refs_dir = args.work_root / "qwen_data" / "refs"
    if not refs_dir.exists():
        tgz = storage_root / "datasets" / "refs_and_qwen.tar.gz"
        assert tgz.exists(), f"Qwen veri arsivi eksik: {tgz}"
        (args.work_root / "qwen_data").mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz, "r:gz") as tar:
            tar.extractall(args.work_root / "qwen_data")

    data_stats: dict[str, Any] = {"eval_only": args.eval_only}
    history: list[dict[str, Any]] = []
    best_val_loss = float("nan")

    from peft import LoraConfig, PeftModel, get_peft_model
    from qwen_tts import Qwen3TTSModel

    if not args.eval_only:
        if not qwen_repo.exists():
            subprocess.check_call(["git", "-C", str(qwen_repo.parent), "clone", "--depth", "1", "https://github.com/QwenLM/Qwen3-TTS.git", str(qwen_repo)])
            qwen_sha = subprocess.run(["git", "-C", str(qwen_repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()[:12]

        train_rows, val_rows, data_stats = _prepare_qwen_manifests(storage_root, args.work_root, args.synth_ratio_cap, args.smoke_only)
        print("Qwen SFT dataset stats:", data_stats)

        if args.smoke_only and run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        cache_tag = "smoke" if args.smoke_only else f"n{len(train_rows)}"
        train_codes_p = args.work_root / f"qwen_train_codes_{cache_tag}.jsonl"
        val_codes_p = args.work_root / f"qwen_val_codes_{cache_tag}.jsonl"
        if not args.smoke_only:
            drive_cache = storage_root / "runs" / "qwen3_astro10" / "codes_cache"
            for cp in (train_codes_p, val_codes_p):
                if not cp.exists() and (drive_cache / cp.name).exists():
                    shutil.copy2(drive_cache / cp.name, cp)

        train_codes = _extract_codes(
            qwen_repo, train_rows, args.work_root / f"qwen_train_abs_{cache_tag}.jsonl", train_codes_p, force=args.smoke_only
        )
        val_codes = _extract_codes(
            qwen_repo, val_rows, args.work_root / f"qwen_val_abs_{cache_tag}.jsonl", val_codes_p, force=args.smoke_only
        )
        guard.checkpoint("codes_ready")

        sys.path.insert(0, str(qwen_repo / "finetuning"))
        from dataset import TTSDataset
        from torch.utils.data import DataLoader

        model_wrap = Qwen3TTSModel.from_pretrained(args.base_model, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
        qmodel = model_wrap.model
        qmodel.speaker_encoder.eval()
        for p in qmodel.speaker_encoder.parameters():
            p.requires_grad = False

        latest_ckpt = run_dir / "checkpoint_latest"
        if (latest_ckpt / "adapter_config.json").exists() and not args.smoke_only:
            print("Onceki LoRA + optimizer durumundan devam ediliyor:", latest_ckpt)
            qmodel.talker = PeftModel.from_pretrained(qmodel.talker, str(latest_ckpt), is_trainable=True)
        else:
            lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
            qmodel.talker = get_peft_model(qmodel.talker, lora_cfg)

        qmodel.talker.print_trainable_parameters()
        trainable_params = [p for p in qmodel.talker.parameters() if p.requires_grad]
        assert trainable_params, "Hic egitilebilir LoRA parametresi bulunamadi!"
        base_talker = qmodel.talker.get_base_model()

        train_ds = TTSDataset(train_codes, model_wrap.processor, qmodel.config)
        val_ds = TTSDataset(val_codes, model_wrap.processor, qmodel.config)
        nw = max(0, int(args.num_workers)) if not args.smoke_only else 0
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=nw,
            collate_fn=functools.partial(_multi_ref_collate, base_collate=train_ds.collate_fn),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=min(args.batch_size, max(1, len(val_ds))),
            shuffle=False,
            num_workers=nw,
            collate_fn=functools.partial(_multi_ref_collate, base_collate=val_ds.collate_fn),
        )
        opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
        epochs_to_run = 1 if args.smoke_only else args.epochs
        steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.grad_accum)))
        total_opt_steps = max(1, steps_per_epoch * epochs_to_run)
        warmup_steps = max(1, int(round(0.05 * total_opt_steps)))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = min(1.0, float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

        start_epoch = 1
        global_step = 0
        best_val_loss = float("inf")
        state_file = latest_ckpt / "training_state.pt"
        if state_file.exists() and not args.smoke_only:
            st = torch.load(state_file, map_location="cpu", weights_only=False)
            opt.load_state_dict(st["optimizer"])
            if "scheduler" in st:
                scheduler.load_state_dict(st["scheduler"])
            start_epoch = int(st.get("epoch", 0)) + 1
            global_step = int(st.get("global_step", 0))
            best_val_loss = float(st.get("best_val_loss", float("inf")))
            print(f"Resumed optimizer at epoch {start_epoch}, global_step={global_step}, best_val={best_val_loss:.4f}")

        def _eval_val() -> float:
            qmodel.talker.eval()
            vsum, vn = 0.0, 0
            with torch.no_grad():
                for vbatch in val_loader:
                    vsum += float(_compute_step_loss(qmodel, base_talker, vbatch).detach())
                    vn += 1
            return vsum / max(1, vn)

        if start_epoch == 1:
            ep0_val = _eval_val()
            history.append({"epoch": 0, "batches_done": 0, "train_loss": None, "val_loss": round(ep0_val, 4)})
            print(f"Epoch 0 (baseline): val_loss={ep0_val:.4f}")

        first_lora_b = [p.detach().clone() for n, p in qmodel.talker.named_parameters() if p.requires_grad and "lora_B" in n]
        if not first_lora_b:
            first_lora_b = [trainable_params[-1].detach().clone()]

        def _save_state(ckpt_dir: Path, ep: int, gstep: int, bval: float) -> None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            qmodel.talker.save_pretrained(str(ckpt_dir))
            torch.save({
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": ep,
                "global_step": gstep,
                "best_val_loss": bval,
                "rng_cpu": torch.get_rng_state(),
            }, ckpt_dir / "training_state.pt")

        for ep in range(start_epoch, epochs_to_run + 1):
            if guard.should_stop():
                break
            qmodel.talker.train()
            opt.zero_grad(set_to_none=True)
            ep_loss_sum = 0.0
            batches_done = 0

            for step_idx, batch in enumerate(train_loader, 1):
                if guard.should_stop():
                    break
                loss = _compute_step_loss(qmodel, base_talker, batch)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"NaN/Inf loss at epoch {ep} step {step_idx}: {loss}")
                (loss / args.grad_accum).backward()
                ep_loss_sum += float(loss.detach())
                batches_done += 1

                if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    opt.step()
                    scheduler.step()
                    opt.zero_grad(set_to_none=True)
                    global_step += 1

                if global_step == 1 and step_idx == min(args.grad_accum, len(train_loader)):
                    cur_b = [p.detach() for n, p in qmodel.talker.named_parameters() if p.requires_grad and "lora_B" in n] or [trainable_params[-1].detach()]
                    delta = sum(float((c - p0).norm().item()) for c, p0 in zip(cur_b, first_lora_b))
                    assert delta > 0.0, "Ilk optimizer adimindan sonra LoRA agirliklari degismedi!"
                    print(f"LoRA ilk adim agirlik degisimi dogrulandi: L2_delta={delta:.6f}")

                if step_idx % 50 == 0:
                    print(f"Epoch {ep} step {step_idx}/{len(train_loader)}: avg_loss={ep_loss_sum / batches_done:.4f} lr={scheduler.get_last_lr()[0]:.2e}", flush=True)

                if step_idx % 200 == 0:
                    _save_state(latest_ckpt, ep - 1, global_step, best_val_loss)
                    guard.checkpoint(f"ep{ep}_step{step_idx}")

            avg_train_loss = ep_loss_sum / max(1, batches_done)
            avg_val_loss = _eval_val()

            ep_dir = run_dir / f"lora_epoch_{ep}"
            _save_state(ep_dir, ep, global_step, best_val_loss)
            if avg_val_loss <= best_val_loss:
                best_val_loss = avg_val_loss
                _save_state(run_dir / "best_lora", ep, global_step, best_val_loss)
            _save_state(latest_ckpt, ep, global_step, best_val_loss)

            history.append({"epoch": ep, "batches_done": batches_done, "train_loss": round(avg_train_loss, 4), "val_loss": round(avg_val_loss, 4)})
            print(f"Epoch {ep}: train_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f} (batches={batches_done})")
            guard.checkpoint(f"epoch_{ep}_done")

        del model_wrap, qmodel, opt, scheduler, train_loader, val_loader
        _clear_cuda()

    # Clean Inference Evaluation from merged LoRA (fresh reload!)
    best_dir = args.lora_dir or (run_dir / "best_lora")
    assert (best_dir / "adapter_config.json").exists(), f"LoRA checkpoint eksik: {best_dir}"
    if not math.isfinite(best_val_loss) and (best_dir / "training_state.pt").exists():
        st_b = torch.load(best_dir / "training_state.pt", map_location="cpu", weights_only=False)
        best_val_loss = float(st_b.get("best_val_loss", float("nan")))

    inf_wrap = Qwen3TTSModel.from_pretrained(args.base_model, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    peft_inf = PeftModel.from_pretrained(inf_wrap.model.talker, str(best_dir), is_trainable=False)
    inf_wrap.model.talker = peft_inf.merge_and_unload()
    inf_wrap.model.talker.eval()

    export_dir = storage_root / "exports" / run_tag
    wav_out = export_dir / "wavs"
    if wav_out.exists():
        shutil.rmtree(wav_out)
    wav_out.mkdir(parents=True, exist_ok=True)

    refs = sorted(refs_dir.glob("*.wav"))
    eval_items = json.loads(DEFAULT_EVAL.read_text(encoding="utf-8"))
    if args.smoke_only:
        eval_items = eval_items[:3]
        refs = refs[:2]

    g_fn = inf_wrap.generate_voice_clone
    g_params = inspect.signature(g_fn).parameters
    sft_meta: dict[str, Any] = {}
    for ref_wav in refs:
        spk = ref_wav.stem
        ref_txt = (refs_dir / f"{spk}.txt").read_text(encoding="utf-8").strip()
        sdir = wav_out / spk
        sdir.mkdir(parents=True, exist_ok=True)
        subset = eval_items if (args.smoke_only or spk in ("antalia__vd-speaker-e4440f86f3f6808056e3", "tsc94__speaker_448")) else eval_items[::6]
        for item in subset:
            spoken = prepare_for_tts(item["raw_text"], dict_path=DEFAULT_DICT, apply_suggest=True)
            kw: dict[str, Any] = {
                "text": spoken,
                "language": "Auto",
                "ref_audio": str(ref_wav),
                "ref_text": ref_txt,
                "max_new_tokens": args.max_new_tokens,
            }
            if "x_vector_only_mode" in g_params:
                kw["x_vector_only_mode"] = (not args.icl_mode)
            if "non_streaming_mode" in g_params:
                kw["non_streaming_mode"] = True
            t0 = time.perf_counter()
            wavs, sr = g_fn(**kw)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            infer_s = time.perf_counter() - t0
            wav = np.asarray(wavs[0], dtype=np.float32)
            dur = len(wav) / float(max(1, sr))
            retry_count = 0
            if dur >= 26.0 or dur < 0.4:
                retry_count = 1
                rt_kw = dict(kw, temperature=0.6, top_p=0.85)
                t1 = time.perf_counter()
                rwavs, rsr = g_fn(**rt_kw)
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                rt_s = time.perf_counter() - t1
                rwav = np.asarray(rwavs[0], dtype=np.float32)
                rdur = len(rwav) / float(max(1, rsr))
                if (0.4 <= rdur < 26.0) or (dur < 0.4 and rdur > dur):
                    wav, sr, dur, infer_s = rwav, rsr, rdur, rt_s
            out_w = sdir / f"{item['id']}.wav"
            sf.write(str(out_w), wav, sr)
            sft_meta[f"{spk}/{item['id']}.wav"] = {
                "spoken_text": spoken,
                "rtf": round(infer_s / max(0.01, dur), 3),
                "retry_count": retry_count,
            }

    (wav_out / "synth_meta.json").write_text(json.dumps(sft_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    del inf_wrap
    _clear_cuda()

    summary = evaluate_directory(
        wav_out,
        DEFAULT_EVAL,
        export_dir / f"{run_tag}_review.html",
        whisper_model="large-v3-turbo",
        skip_whisper=args.skip_whisper,
        skip_utmos=True,
    )

    if not args.smoke_only:
        showcase_dir = storage_root / "ornek_sesler_dinle" / "05_egitilmis_qwen3_lora_5k5e"
        showcase_dir.mkdir(parents=True, exist_ok=True)
        for r in refs:
            for sample_id in ("ast_01.wav", "ast_07.wav", "tr_01.wav"):
                sw = wav_out / r.stem / sample_id
                if sw.exists():
                    shutil.copy2(sw, showcase_dir / f"{r.stem}__{sample_id}")

    ck_end = guard.checkpoint("qwen_sft_complete")
    report = {
        "base_model": args.base_model,
        "run_name": run_tag,
        "qwen_repo_sha": qwen_sha,
        "smoke_only": args.smoke_only,
        "eval_only": args.eval_only,
        "icl_mode": args.icl_mode,
        "max_new_tokens": args.max_new_tokens,
        "dataset": data_stats,
        "history": history,
        "best_val_loss": round(best_val_loss, 4) if math.isfinite(best_val_loss) else None,
        "best_lora_dir": str(best_dir),
        "eval_summary": summary,
        "cu_checkpoint": ck_end,
    }
    (export_dir / "qwen_sft_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("QWEN_SFT_DONE")


if __name__ == "__main__":
    main()
