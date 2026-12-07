# FoG-Detection

Parkinson hastalarında giyilebilir IMU sinyallerinden Freezing of Gait (FoG) analizi için ders projesi. İlk aşama proje ortamı ve FoG-STAR veri setinin keşfidir; model eğitimi bu kapsama dahil değildir.

## Kurulum

Ubuntu/Linux üzerinde Python 3.12.12 proje dizinine izole olarak kurulur; sistem Python’una paket eklenmez:

```bash
bash scripts/bootstrap_env.sh
source .venv/bin/activate
```

Bağımlılıklar [`requirements.lock`](requirements.lock) dosyasındaki tam sürümlerle kurulur; PyTorch CUDA 13.0 paketi mevcut NVIDIA sürücüsüyle doğrulanmıştır.

## Veri seti ve EDA

Ham dosyaları belirtilen Zenodo kaydından indirip checksum doğrulamak için:

```bash
python scripts/download_dataset.py
```

Gerçek veri keşif raporu ve 300 DPI grafikleri üretmek için:

```bash
python scripts/run_eda.py
```

Veriler `data/raw/`, rapor `artifacts/results/`, görseller `artifacts/figures/` altındadır. Ham veri ve üretilen çıktılar Git'e eklenmez. Zenodo kaydı: [10.5281/zenodo.17838806](https://doi.org/10.5281/zenodo.17838806), CC BY 4.0.

Testler: `python -m pytest`.
