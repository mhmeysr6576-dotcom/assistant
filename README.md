# Assistant Local Model

API anahtarı veya harici bir model servisi kullanmadan sıfırdan eğitilebilen küçük bir dil modeli projesidir. Bu repository önce yerel model tabanını, sonraki adımlarda pixel yüzlü masaüstü asistanı için temel oluşturmayı hedefler.

## Özellikler

- Karakter seviyesinde tokenizer
- Causal maske kullanan küçük Transformer dil modeli
- Yerel metin verisiyle eğitim komutu
- Kaydedilen checkpoint ile metin üretme komutu
- API anahtarı gerektirmeyen çalışma akışı

## Kurulum

Python 3.10 veya daha yeni bir sürüm gereklidir.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Eğitim

Yerel bir metin dosyasından model eğitin:

```bash
python -m assistant.train \
  --text-file example.txt \
  --epochs 10 \
  --sequence-length 64 \
  --output-dir .checkpoints
```

## Metin üretimi

Eğitilen checkpoint ile metin üretin:

```bash
python -m assistant.generate \
  --checkpoint .checkpoints/checkpoint.pt \
  --prompt "Merhaba" \
  --max-new-tokens 100
```

## Test

```bash
pytest
```

## Tiny asistan demo

`data/assistant_qa.txt`, 50 soru-cevap çiftinden oluşan tiny sentetik veri setidir. `models/tiny-assistant.pt`, bu veri setiyle 120 epoch eğitilmiş 322 KB checkpoint'tir.

Hazır checkpoint ile soru sormak:

```bash
python -m assistant.generate \
  --checkpoint models/tiny-assistant.pt \
  --prompt $'Soru: Python nedir?\nCevap: ' \
  --max-new-tokens 120 \
  --temperature 0.7 \
  --stop-on-blank-line
```

Demo eğitimi yeniden üretmek:

```bash
python -m assistant.train \
  --text-file data/assistant_qa.txt \
  --output-dir .checkpoints \
  --epochs 120 \
  --sequence-length 64 \
  --stride 1 \
  --max-seq-len 64 \
  --d-model 64 \
  --nhead 4 \
  --num-layers 2 \
  --dim-feedforward 128 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --device cpu
```

Bu checkpoint yalnızca tiny demo amaçlıdır; genel bilgi veya üretim asistanı değildir. Daha anlamlı sonuçlar için daha büyük ve çeşitli veri seti gerekir. Eğitim ve üretim tamamen yerel dosyalarla çalışır.

## Masaüstü asistan

```bash
python -m assistant.desktop
```

Pixel yüz sekmelerin kenarında gösterilir. Ayarlar sekmesinde asistan türü, model yolu, yerel sunucu URL'si, context boyutu, thread sayısı, temperature ve izin tercihleri bulunur. Tkinter Python kurulumunuzda varsayılan olarak gelir; Linux'ta `python3-tk` paketi gerekebilir.

4 GB RAM için önerilen yerel model: **Llama 3.2 1B Instruct, Q4_K_M**. Context boyutunu 512 tutun; 3B ve üzeri modeller 4 GB RAM'de zorlanır. Modeli llama.cpp ile indirip sunucuyu loopback üzerinde başlatabilirsiniz:

```bash
llama-server -m /path/to/model.gguf -c 512 --threads 4 --host 127.0.0.1 --port 8080
```

Ardından Ayarlar sekmesinde **Local LLM** seçip model yolunu ve `http://127.0.0.1:8080` adresini girin.
