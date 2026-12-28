"""Colab GPU algilama, G4/L4/A100/T4 profil secimi ve sert CU butce koruyucusu."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

GPU_PROFILES: dict[str, dict] = {
    "G4": {
        "label": "NVIDIA RTX PRO 6000 Blackwell (96 GB)",
        "cu_per_hr": 10.1,
        "piper_batch": 64,
        "qwen_batch": 16,
        "precision": "bf16-mixed",
    },
    "H100": {
        "label": "NVIDIA H100 (80 GB)",
        "cu_per_hr": 20.0,
        "piper_batch": 64,
        "qwen_batch": 16,
        "precision": "bf16-mixed",
    },
    "A100": {
        "label": "NVIDIA A100 (40/80 GB)",
        "cu_per_hr": 15.0,
        "piper_batch": 48,
        "qwen_batch": 8,
        "precision": "bf16-mixed",
    },
    "L4": {
        "label": "NVIDIA L4 (24 GB)",
        "cu_per_hr": 4.8,
        "piper_batch": 32,
        "qwen_batch": 4,
        "precision": "bf16-mixed",
    },
    "T4": {
        "label": "NVIDIA T4 (16 GB)",
        "cu_per_hr": 2.0,
        "piper_batch": 16,
        "qwen_batch": 2,
        "precision": "16-mixed",
    },
    "UNKNOWN_GPU": {
        "label": "Bilinmeyen GPU (guvenli muhafazakar tarife)",
        "cu_per_hr": 10.1,
        "piper_batch": 32,
        "qwen_batch": 4,
        "precision": "bf16-mixed",
    },
    "CPU": {
        "label": "CPU Runtime (0 CU)",
        "cu_per_hr": 0.0,
        "piper_batch": 8,
        "qwen_batch": 1,
        "precision": "32-true",
    },
}


def detect_gpu(nvidia_output: str | None = None) -> str:
    """Bagli donanimi algilar ve GPU_PROFILES anahtarini dondurur."""
    if nvidia_output is None:
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            nvidia_output = res.stdout.strip() if res.returncode == 0 else ""
        except OSError:
            nvidia_output = ""

    raw = (nvidia_output or "").strip()
    if not raw or "no devices" in raw.lower() or "failed" in raw.lower():
        return "CPU"

    upper = raw.upper()
    if "RTX PRO 6000" in upper or "PRO 6000" in upper or "BLACKWELL" in upper or "G4" in upper:
        return "G4"
    if "H100" in upper:
        return "H100"
    if "A100" in upper:
        return "A100"
    if "L4" in upper:
        return "L4"
    if "T4" in upper:
        return "T4"
    return "UNKNOWN_GPU"


def get_gpu_profile(gpu_key: str | None = None) -> dict:
    """Verilen veya algilanan GPU icin batch/precision/CU profilini dondurur."""
    key = gpu_key or detect_gpu()
    if key not in GPU_PROFILES:
        key = "UNKNOWN_GPU"
    return {"gpu_key": key, **GPU_PROFILES[key]}


class BudgetGuard:
    """Google AI Pro aylik 200 CU hakkini asmamak icin kalici CU takip ve sert durdurma."""

    def __init__(
        self,
        ledger_path: str | Path,
        run_name: str,
        run_cu_cap: float,
        monthly_hard_cap: float = 160.0,
        gpu_key: str | None = None,
        time_fn: Callable[[], float] | None = None,
        month_key: str | None = None,
    ):
        self.ledger_path = Path(ledger_path)
        self.run_name = run_name
        self.run_cu_cap = float(run_cu_cap)
        self.monthly_hard_cap = float(monthly_hard_cap)
        self.profile = get_gpu_profile(gpu_key)
        self.gpu_key = self.profile["gpu_key"]
        self.cu_per_hr = float(self.profile["cu_per_hr"])
        self._time = time_fn or time.time
        self.month_key = month_key or datetime.now(timezone.utc).strftime("%Y-%m")
        self._started_at: float | None = None
        self._last_tick: float | None = None
        self.run_cu_used: float = 0.0
        self._run_id: str = ""

    def _load_ledger(self) -> dict:
        if self.ledger_path.exists():
            try:
                return json.loads(self.ledger_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                backup = self.ledger_path.with_name(f"{self.ledger_path.name}.corrupt.{int(self._time())}")
                shutil.copy2(self.ledger_path, backup)
                raise RuntimeError(
                    f"Bozuk CU defteri tespit edildi ({self.ledger_path}); yedek alindi: {backup}"
                ) from exc
        return {"months": {}, "runs": []}

    def _save_ledger(self, data: dict) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.ledger_path)

    def monthly_cu_used(self) -> float:
        data = self._load_ledger()
        return float(data.get("months", {}).get(self.month_key, 0.0))

    def start(self) -> dict:
        used = self.monthly_cu_used()
        if self.cu_per_hr > 0 and used >= self.monthly_hard_cap:
            raise RuntimeError(
                f"Aylik CU sert siniri doldu ({used:.2f} / {self.monthly_hard_cap:.2f} CU). "
                "GPU yakmamak icin egitim durduruldu."
            )
        if self.run_cu_cap <= 0 and self.cu_per_hr > 0:
            raise RuntimeError("GPU oturumunda run_cu_cap > 0 olmalidir.")

        now = self._time()
        self._started_at = now
        self._last_tick = now
        self.run_cu_used = 0.0
        self._run_id = f"{self.run_name}_{int(now)}"

        data = self._load_ledger()
        data.setdefault("months", {}).setdefault(self.month_key, 0.0)
        data.setdefault("runs", []).append(
            {
                "run_id": self._run_id,
                "run_name": self.run_name,
                "month": self.month_key,
                "gpu_key": self.gpu_key,
                "cu_per_hr": self.cu_per_hr,
                "run_cu_cap": self.run_cu_cap,
                "cu_used": 0.0,
                "notes": ["started"],
            }
        )
        self._save_ledger(data)

        status = {
            "gpu_key": self.gpu_key,
            "label": self.profile["label"],
            "cu_per_hr": self.cu_per_hr,
            "piper_batch": self.profile["piper_batch"],
            "qwen_batch": self.profile["qwen_batch"],
            "precision": self.profile["precision"],
            "monthly_cu_used": round(used, 3),
            "monthly_hard_cap": self.monthly_hard_cap,
            "run_cu_cap": self.run_cu_cap,
            "max_wall_seconds": self.max_wall_seconds(),
        }
        print(
            f"[BudgetGuard] GPU={self.gpu_key} ({self.profile['label']}) | "
            f"Oran={self.cu_per_hr:.2f} CU/saat | Aylik={used:.2f}/{self.monthly_hard_cap:.1f} CU | "
            f"Oturum siniri={self.run_cu_cap:.1f} CU | Max sure={self.max_time_lightning()}"
        )
        return status

    def checkpoint(self, note: str = "") -> dict:
        if self._last_tick is None:
            self.start()
        now = self._time()
        elapsed_sec = max(0.0, now - float(self._last_tick))
        self._last_tick = now
        delta_cu = (elapsed_sec / 3600.0) * self.cu_per_hr
        self.run_cu_used += delta_cu

        data = self._load_ledger()
        months = data.setdefault("months", {})
        months[self.month_key] = round(float(months.get(self.month_key, 0.0)) + delta_cu, 4)
        for item in reversed(data.get("runs", [])):
            if item.get("run_id") == self._run_id:
                item["cu_used"] = round(self.run_cu_used, 4)
                if note:
                    item.setdefault("notes", []).append(note)
                break
        self._save_ledger(data)

        monthly_total = float(months[self.month_key])
        stop = self.should_stop(monthly_total=monthly_total)
        if note or stop:
            print(
                f"[BudgetGuard] Checkpoint({note or 'tick'}): oturum={self.run_cu_used:.2f}/{self.run_cu_cap:.1f} CU | "
                f"aylik={monthly_total:.2f}/{self.monthly_hard_cap:.1f} CU | durdur={stop}"
            )
        return {
            "delta_cu": delta_cu,
            "run_cu_used": self.run_cu_used,
            "monthly_cu_used": monthly_total,
            "should_stop": stop,
        }

    def _live_delta_cu(self) -> float:
        if self._last_tick is None or self.cu_per_hr <= 0:
            return 0.0
        elapsed = max(0.0, self._time() - float(self._last_tick))
        return (elapsed / 3600.0) * self.cu_per_hr

    def should_stop(self, monthly_total: float | None = None) -> bool:
        if self.cu_per_hr <= 0:
            return False
        m_used = self.monthly_cu_used() if monthly_total is None else monthly_total
        live = 0.0 if monthly_total is not None else self._live_delta_cu()
        return (self.run_cu_used + live) >= self.run_cu_cap or (m_used + live) >= self.monthly_hard_cap

    def max_wall_seconds(self) -> int:
        if self.cu_per_hr <= 0:
            return 12 * 3600
        live = self._live_delta_cu()
        monthly_rem = max(0.0, self.monthly_hard_cap - (self.monthly_cu_used() + live))
        run_rem = max(0.0, self.run_cu_cap - (self.run_cu_used + live))
        allowed_cu = min(monthly_rem, run_rem)
        return max(0, int((allowed_cu / self.cu_per_hr) * 3600))

    def max_time_lightning(self) -> str:
        """PyTorch Lightning --trainer.max_time DD:HH:MM:SS bicimi."""
        secs = max(60, self.max_wall_seconds())
        days, rem = divmod(secs, 86400)
        hours, rem = divmod(rem, 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{days:02d}:{hours:02d}:{minutes:02d}:{seconds:02d}"
