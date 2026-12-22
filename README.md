# Assistant Local Model

API anahtarı veya harici bir model servisi kullanmadan sıfırdan eğitilebilen küçük bir dil modeli projesidir. Bu repository önce yerel model tabanını, sonraki adımlarda pixel yüzlü masaüstü asistanı için temel oluşturmayı hedefler.

## Kapsam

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

## Geliştirme durumu

Proje iskeleti oluşturulmuştur. Tokenizer, model, eğitim ve üretim implementasyonu takip eden branch'te tamamlanır.
