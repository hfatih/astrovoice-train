# AstroVoice-Train

**AstroNews (`astronews.com.tr`)** ve yerel **AstroVoice Studio** için **5 kız + 5 erkek** konuşmacılı, **uzay/astronomi terimleri öncelikli** Türkçe TTS eğitim hattı ve Google Colab **G4 (RTX PRO 6000 96 GB)** + `colab-mcp` çalışma alanı.

---

## Neden bu yapı?

1. **Canlı site CPU'da çalışıyor (`astronews.com.tr`, Keyubu 4 çekirdek CPU, GPU yok):**
   - **Track 1 & Track 2 (`OHF-Voice/piper1-gpl` VITS → ONNX):** 10 konuşmacılı (5 kız + 5 erkek) tek kompakt `.onnx` modeli üretir; doğrudan `piper-tts` ile CPU'da ~2–4× gerçek zaman hızında çalışır.
2. **Yerel RTX 4070 ve yüksek doğallık gerektiren projeler için:**
   - **Track 3 (`Qwen3-TTS` Türkçe tabanlı):** Zaten ~2.277 saat Türkçe konuşma ile eğitilmiş `erkamk/qwen3-0.6b-tr` / `erkamk/qwen3-tts-tiny-tr` (Apache-2.0) tabanında 10 ses profili + AstroNews uzay alanı ince ayarı yapar; ister RTX 4070'te çalıştırılır ister Piper Track 2 için %0–1 CER doğrulamalı uzay cümlesi takviyesi üretir.

---

## Google AI Pro (200 CU / ay) & G4 (96 GB) Bütçe Planı

| Aşama | Notebook | Önerilen Runtime | Saatlik Tüketim | Tahmini Maliyet | Sert Durdurma (`run_cu_cap`) |
| --- | --- | --- | --- | --- | --- |
| Faz 0: Sözlük & Eval (yerel) | `astro_lexicon/mine_astronews.py` | Yerel Python | 0 CU | **0 CU** | — |
| Faz 0: Veri Tarama & 5K+5E Seçimi | `01_data_curation_cpu.ipynb` | **Colab CPU** | 0 CU | **0 CU** | — (GPU görürse durur) |
| Track 1: 1K+1E Pilot (Piper VITS) | `02_piper_pilot_1f1m.ipynb` | **Colab G4** (yedek L4) | ~6,7–10,1 CU/sa (L4: ~4,8) | **~7–12 CU** | `14.0 CU` |
| Track 2: 5K+5E Tam Model (Piper VITS) | `03_piper_full_5f5m.ipynb` | **Colab G4** (yedek L4) | ~6,7–10,1 CU/sa | **~45–75 CU** | Oturum `30.0 CU` / Toplam `80.0 CU` |
| Track 3: Qwen3-TTS TR + Uzay | `04_qwen3_tts_tr_gpu.ipynb` | **Colab G4** (yedek L4) | ~6,7–10,1 CU/sa | **~20–40 CU** | Oturum `25.0 CU` / Toplam `45.0 CU` |
| **Küresel Aylık Üst Sınır** | `budget_guard.py` | — | — | **~75–127 CU** | **`160.0 CU` (40 CU emniyet payı)** |

> **Fatura uyarısı:** Google AI Pro aylık 200 CU verir; kredi bitince ücretsiz katmana düşer, otomatik ek fatura kesmez. Yine de her eğitim başında Colab sağ üstten **RAM/Disk → Kaynakları görüntüle (View resources)** ile canlı CU bakiyeni ve saatlik oranı kontrol et.

---

## Colab G4 + `colab-mcp` Bağlantısı

1. Antigravity MCP ayarında (`~/.gemini/config/mcp_config.json`) `colab-mcp` kayıtlıdır (`uvx git+https://github.com/googlecolab/colab-mcp`).
2. Antigravity'de `... > MCP Servers` menüsünden MCP sunucularını yenile.
3. Tarayıcıda Google Colab'ı aç (`https://colab.research.google.com/`), sağ üstten **Çalışma zamanı türünü değiştir**:
   - `01_data_curation_cpu.ipynb` için **CPU** seç (0 CU!).
   - `02`, `03`, `04` için **G4** (RTX PRO 6000 Blackwell 96 GB; yoksa **L4**) seç.
4. `serdarcaglar/turkish-tts-audiobooks` veri seti otomatik erişim onayı (`gated: auto`) ister: Hugging Face sayfasında tek tıkla koşulları kabul edip Colab sol menüdeki **Secrets (Anahtar simgesi)** bölümüne `HF_TOKEN` ekle.

---

## Klasör Yapısı

```text
astrovoice-train/
├── budget_guard.py                   # GPU algılama, batch seçimi ve CU bütçe kilidi
├── astro_lexicon/
│   ├── mine_astronews.py             # AstroNews news.json terim madenciliği
│   ├── astronomy_tr_expanded.json    # 120+ terimli genişletilmiş astronomi sözlüğü
│   └── eval_sentences_tr.json        # 60 cümlelik TR + Uzay test seti
├── scripts/
│   ├── normalize_for_tts.py          # astrovoice_core uyumlu konuşma metni normalizer
│   ├── eval_tts_quality.py           # RTF + Whisper WER/CER + HTML dinleme raporu
│   └── infer_local_gpu.py            # RTX 4070 8 GB için Qwen3-TTS çıkarım betiği
├── notebooks/
│   ├── 01_data_curation_cpu.ipynb
│   ├── 02_piper_pilot_1f1m.ipynb
│   ├── 03_piper_full_5f5m.ipynb
│   └── 04_qwen3_tts_tr_gpu.ipynb
└── tests/
    └── test_pipeline_local.py
```

Google Drive çalışma kökü: `/content/drive/MyDrive/astrovoice-train/`
Yerel Colab SSD çalışma kökü: `/content/work/` (veri okuma hızını katlar; checkpoint'ler periyodik olarak Drive'a yazılır).
