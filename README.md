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

Modelin kaliteli cevaplar üretmesi için yeterli ve alakalı metin verisiyle eğitilmesi gerekir. Eğitim ve üretim tamamen yerel dosyalarla çalışır.
