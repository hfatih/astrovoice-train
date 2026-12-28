# Lisans ve Atıf Kuralları

Bu projedeki her bileşen kendi lisansına tabidir. Eğitim öncesi ve model yayımı sırasında aşağıdaki kurallara uyulur:

## 1. Proje Kodu (`astrovoice-train`)
- **Lisans:** `GPL-3.0-only` (`OHF-Voice/piper1-gpl` ile uyumlu).
- Kendi yazdığımız betikler, notebook'lar ve sözlükler bu kapsamdadır.

## 2. Eğitim Veri Setleri

### A) `KaanAydinli/tsc-tr-filtered-94h-clean`
- **Lisans:** **MIT** (`issai/Turkish_Speech_Corpus` türevi).
- **Atıf (Önerilen):**
  - Saida Mussakhojayeva, Kaisar Dauletbek, Rustem Yeshpanov, Huseyin Atakan Varol (2023), *"Multilingual Speech Recognition for Turkic Languages"*, *Information*, 14(2):74, DOI: `10.3390/info14020074`.
  - Filtreleme: `ulaspolat/tsc-tr-filtered-94h`; yazım onarımı: `KaanAydinli/tsc-tr-filtered-94h-clean`.

### B) `serdarcaglar/turkish-tts-audiobooks`
- **Lisans:** **`open-weights-with-attribution`** (Özel açık ağırlık şartı — `gated: auto`).
- **Zorunlu Yükümlülükler:**
  1. Bu veri setiyle eğitilen herhangi bir model, ürün veya yayında `serdarcaglar/turkish-tts-audiobooks` veri setine **açıkça atıf yapılmalıdır**.
  2. Bu veri seti kullanılarak eğitilen model ağırlıkları ekip dışına sunulduğu gün, **MIT, Apache-2.0 veya CC-BY gibi ticari kullanıma ve yeniden dağıtıma izin veren açık bir lisansla kamuya açık yayımlanmalıdır**.
  3. **Kapalı ağırlık veya yalnızca API üzerinden kapalı model sunumu yasaktır.**
  - Yalnızca kapalı/özel model üretmek istersen Notebook 01 içinde `USE_AUDIOBOOKS = False` yapıp sadece MIT lisanslı `KaanAydinli/tsc-tr-filtered-94h-clean` kullanabilirsin.

### C) `cloud0day3/antalia-voice-corpus`
- **Lisans:** **CC-BY 4.0** (kapısız).
- **Kapsam:** ~5 saat / 1.073 klip, 24 kHz stüdyo kalitesinde kadın sesi; ticari kullanım serbesttir, model ve yayında atıf zorunludur.

### D) `cloud0day3/alania-synthetic-speech-tr` (`cc-by` ve `voices` alt kümeleri)
- **Lisans:** **CC-BY 4.0** (kapısız, 48 kHz); ticari kullanım serbesttir, model ve yayında atıf zorunludur.
- **Kritik Uyarı:** Aynı depodaki `cc-by-sa` alt kümesi ShareAlike lisans çatışması nedeniyle **KESİNLİKLE KULLANILMAZ**. Yalnızca `cc-by` ve `voices` alt kümeleri kullanılır.

### E) `freyavoice/freya-tr-eval`
- **Lisans:** **CC-BY 4.0** (kapısız).
- **Kapsam:** 495 Türkçe değerlendirme cümlesi; kıyaslama ve doğrulama amaçlıdır, atıf gerektirir.

## 3. Taban Modeller ve Warmstart Checkpoint'leri

- **`OHF-Voice/piper1-gpl`:** Motor **GPL-3.0-or-later**.
- **Warmstart Checkpoint Uyarısı (`rhasspy/piper-checkpoints`):**
  - `tr/tr_TR/dfki/medium` checkpoint'i ve veri seti **CC BY-NC-SA 4.0** (Ticari Olmayan / Paylaş-Benzeri) lisanslıdır **ve tek konuşmacılıdır** (`num_speakers=1`).
  - Bu nedenle **ticari/açık Track 1 ve Track 2 eğitimlerinde DFKI warmstart olarak KULLANILMAZ**. Bunun yerine çok konuşmacılı **`en/en_US/libritts_r/medium/best.ckpt`** (**CC-BY 4.0**, 904 konuşmacılı `libritts_r`) kullanılır (çıktı ağırlıkları `audiobooks` şartıyla uyumlu biçimde açık lisansla paylaşılabilir).
- **`erkamk/qwen3-0.6b-tr` ve `erkamk/qwen3-tts-tiny-tr`:** **Apache-2.0**.
  - Taban: `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (**Apache-2.0**).
  - İnce ayar sonrası çıkan adaptör/model ağırlıkları **Apache-2.0** uyumludur (eğer eğitimde `turkish-tts-audiobooks` kullanıldıysa ağırlıkların kamuya açık paylaşılması şartı yine geçerlidir).
