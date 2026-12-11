# stockforecast kullanım kılavuzu

Bu kılavuz, programı her hafta kullanacak kişi içindir. Programlama bilmeniz
gerekmez. Komutları Terminal'e kopyalayıp yapıştırmanız yeterli.

Program, ABD hisselerinin 12 hafta sonraki ortalama fiyatını tahmin eder.
Tahmin bir deneydir, yatırım tavsiyesi değildir.

Tüm komutlar proje klasöründe çalışır. Önce klasöre geçin:

```bash
cd ~/Documents/projects/stockforecast
```

## 1. İlk kurulum (bir kez)

### 1.1 Python ortamı (.venv)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,news]"
```

Her yeni Terminal penceresinde önce şunu çalıştırın:

```bash
source .venv/bin/activate
```

### 1.2 Anahtarlar (.env dosyası)

Proje klasöründe `.env` adında bir dosya oluşturun. İçine üç satır yazın:

```
FRED_API_KEY=buraya_fred_anahtarı
FINNHUB_API_KEY=buraya_finnhub_anahtarı
SEC_USER_AGENT_EMAIL=sizin@epostaniz.com
```

- FRED anahtarı ücretsizdir: fred.stlouisfed.org üzerinden hesap açıp alınır.
- Finnhub anahtarı ücretsizdir: finnhub.io üzerinden alınır.
- SEC anahtar istemez. Sadece iletişim için bir e-posta adresi ister.

Kontrol etmek için:

```bash
python -m stockforecast config show
```

Anahtarların yanında `set` yazmalı. Anahtarın kendisi ekrana yazılmaz.

## 2. İlk tam kurulum çalıştırması

İlk çalıştırma tüm geçmişi indirir ve her şeyi hesaplar. Bir saat veya daha
uzun sürebilir. Bilgisayarın uyumamasına dikkat edin.

```bash
bash run_pipeline.sh
```

Bu komut sırayla şunları yapar: hisse listesini kontrol eder, verileri
indirir, özellikleri hesaplar, veri setini kurar, modeli eğitir, modeli
değerlendirir ve kayıtlı tahminleri puanlar.

Sonunda `Refresh finished: every step succeeded (exit code 0).` yazıyorsa her
şey tamamdır.

Önce ne yapılacağını görmek isterseniz (hiçbir şey değişmez):

```bash
python -m stockforecast refresh --dry-run
```

## 3. Tahmin almak (predict)

```bash
python -m stockforecast predict AAPL NVDA
```

Program önce bu hisselerin güncel verisini indirir. Sadece kayıtlı veriyle
çalışmak için `--no-fetch` ekleyin:

```bash
python -m stockforecast predict AAPL --no-fetch
```

Her hisse için ekrana bir rapor yazılır. Aynı rapor `predictions/` klasörüne
`.md` ve `.json` dosyası olarak da kaydedilir.

### Raporun bölümleri

**Header (başlık).** Hangi model kullanıldı, tahmin hangi cuma gününe göre
yapıldı (`as_of`), o günün kapanış fiyatı (`base close`) ve hedef hafta
(`Target week`). Hedef hafta, 12 hafta sonraki pazartesi-cuma haftasıdır.

**Forecast (tahmin).**
- `y_total_hat`: hisse için beklenen 12 haftalık getiri (log getiri). +0.03
  yaklaşık %3 artış demektir.
- `y_spy_hat`: piyasa (SPY) için beklenen getiri.
- `y_excess_hat`: hissenin piyasadan farkı.
- `price_hat`: hedef haftanın beklenen ortalama fiyatı. Yaklaşık bir değerdir.

**Intervals (aralıklar).** Fiyatın düşebileceği aralıklar: %50, %80 ve %90.
Her satırın sonunda `historically covered` yazar. Bu, geçmişte gerçek fiyatın
bu aralığa ne sıklıkla düştüğüdür. Örnek: `90% interval ... historically
covered 86%` ise %90 denilen aralık geçmişte %86 tuttu. Yani aralıklar biraz
dar. Aralık yerine `Intervals: none` yazıyorsa yeterli geçmiş hata kaydı yoktur.

**Contributions (katkılar).** Tahmini oluşturan parçalar. Her modül için
ağırlık (`w`), modülün tahmini (`pred`) ve çarpımı yazar. `w_zero` "değişim
yok" tahmininin ağırlığıdır. Büyük `w_zero`, modelin temkinli olduğunu gösterir.

**Integrity (bütünlük).** Kullanılan verinin ne kadarının mevcut olduğu.
`integrity_score 1.00` hiç eksik yok demektir. Eksik her özellik, eksiklik
nedeniyle birlikte listelenir. Program eksik veriyi asla uydurmaz.

**Data freshness (veri tazeliği).** Tahmin günü görülebilen en son fiyat
tarihi, en son 10-K/10-Q ve 8-K bildirimi, en son makro veri ve son 7 gündeki
haber sayısı. Tarihler eskiyse önce verileri güncelleyin.

**Skill (beceri uyarısı).** Modelin değerlendirmede "değişim yok" tahminini
yenip yenemediği. Şu an yenemiyor. Bu uyarı her zaman yazılır. Sayıları deney
olarak görün.

### Eski tahminleri puanlamak

```bash
python -m stockforecast predict score
```

Hedef haftası geçmiş tahminlerin gerçek fiyatla karşılaştırmasını gösterir.
Henüz zamanı gelmeyenler, puanlanabilecekleri tarihle listelenir.

## 4. Haftalık güncelleme (refresh)

Tek komut her şeyi günceller:

```bash
python -m stockforecast refresh
```

Sadece yeni veya etkilenen kısımlar yeniden hesaplanır. Bu yüzden haftalık
çalıştırma genelde dakikalar sürer.

Adımlar şunlardır:

1. Hisse listesi kontrolü (`universe check`)
2. Veri indirme: fiyatlar, SEC bildirimleri, makro veriler, Fed beklentileri, haberler
3. Haber duygu puanı ve özellik hesaplama (sadece eksik veya etkilenen satırlar)
4. Veri seti kurma ve sızıntı kontrolü (`leak-check`)
5. Yeni modeli eğitme (eski modeller silinmez)
6. Yeni modeli değerlendirme
7. Yeni model ancak 4-6 adımları başarılıysa "güncel model" olur. Aksi halde
   eski model kullanılmaya devam eder ve özet nedenini yazar.
8. Kayıtlı tahminleri puanlama

Faydalı seçenekler:

```bash
python -m stockforecast refresh --predict AAPL,NVDA,XOM
python -m stockforecast refresh --skip-fetch --no-train
python -m stockforecast refresh --dry-run
```

- `--predict AAPL,NVDA`: güncellemeden sonra bu hisseler için tahmin yapar.
- `--skip-fetch`: veri indirmez.
- `--no-train`: model eğitmez, güncel model değişmez.
- `--dry-run`: sadece ne yapılacağını yazar, hiçbir şeyi değiştirmez.

Özette şunlar yazar: modelden bu yana yeni etiketlenen hafta sayısı, eklenen
satırlar, yeni ve eski modelin yan yana karşılaştırması, tahmin kaydının
toplamları ve bir sonraki puanlama tarihleri.

Aynı anda iki güncelleme çalışamaz. Program `data/refresh.lock` dosyası
kullanır. Yarım kalmış eski bir kilit varsa program bunu söyler ve siler.

## 5. Otomatik haftalık çalıştırma (zamanlama)

Kurulum, her cumartesi saat 10:00'da güncellemeyi otomatik çalıştırır:

```bash
bash scripts/install_weekly_refresh.sh
```

Önce ne yapacağını görmek için:

```bash
bash scripts/install_weekly_refresh.sh --dry-run
```

Kurulduğunu kontrol etmek için:

```bash
launchctl list | grep stockforecast
```

Bir satır görünüyorsa kuruludur.

Mac cumartesi 10:00'da uykudaysa, güncelleme Mac uyanınca çalışır. Mac
tamamen kapalıysa o hafta atlanır. Elle `bash run_pipeline.sh` çalıştırabilirsiniz.

Zamanlamayı kaldırmak için:

```bash
bash scripts/uninstall_weekly_refresh.sh
```

## 6. Kayıtlara (log) bakmak

Her güncelleme `logs/` klasörüne iki dosya yazar:

- `logs/refresh_<tarih>.log`: ekrana yazılan her şey
- `logs/refresh_<tarih>.json`: adımlar, süreler, sonuç ve model adları

En son kaydın sonunu görmek için:

```bash
ls -t logs/refresh_*.log | head -1
tail -40 "$(ls -t logs/refresh_*.log | head -1)"
```

Zamanlanmış çalıştırmanın kendi çıktısı da şuradadır:
`logs/launchd_refresh.out.log` ve `logs/launchd_refresh.err.log`.

`run_pipeline.sh` ayrıca proje klasörüne `pipeline_log_<tarih>.txt` yazar.

Tarih UTC saatiyle yazılır. Türkiye saati UTC+3'tür.

## 7. Güncelleme durursa ne yapmalı?

Güncelleme ilk hatada durur ve özetin sonunda `Refresh STOPPED at ...` yazar.
Güncel model değişmez, eski model kullanılmaya devam eder.

**Hisse listesi kontrolü (universe check) FAIL.** Özet, başarısız hisseleri ve
nedenlerini listeler. Örnek neden: hisse SEC listesinde yok veya fiyat geçmişi
yok. Yapılacak iş: `configs/tickers.yaml` dosyasından o hisseyi çıkarın veya
düzeltin. Geçen hisselerin listesi `configs/tickers_checked.yaml` dosyasındadır.
Program listeyi kendisi değiştirmez. Sonra güncellemeyi yeniden çalıştırın.

**Ağ hatası (internet, site yanıt vermiyor).** Bir süre bekleyip yeniden
çalıştırın. Zaten indirilmiş veri tekrar indirilmez.

```bash
python -m stockforecast refresh
```

Hata `FRED_API_KEY is missing` gibi bir anahtar hatasıysa `.env` dosyasını
kontrol edin.

**Sızıntı kontrolü (leak-check) hatası.** Gelecekten bilgi sızdığı anlamına
gelir. Model yayımlanmaz. Kaydı (`logs/refresh_<tarih>.log`) geliştiriciye gönderin.

**"another refresh is running".** Başka bir güncelleme çalışıyor. Bitmesini
bekleyin.

## 8. Hisse eklemek veya çıkarmak

Hisseler `configs/tickers.yaml` dosyasındadır. Her hisse üç satırdır:

```yaml
- ticker: AAPL
  sector: Technology
  sector_etf: XLK
```

Eklemek için yeni bir blok yazın. Çıkarmak için bloğu silin. Sonra:

```bash
python -m stockforecast universe check
python -m stockforecast refresh
```

Yeni hissenin geçmişi indirilir ve özellikleri hesaplanır. Diğer hisselerde
sadece kesitsel sıralamalar (xs) yeniden hesaplanır.

Listeye girmemiş bir hisse için de tahmin alabilirsiniz. Sektör ve sektör
ETF'ini vermeniz gerekir. Model bu şirketi hiç görmediği için uyarı yazılır:

```bash
python -m stockforecast predict TSLA --sector "Consumer Discretionary" --sector-etf XLY
```

## 9. Eski modelleri temizlemek

Her güncelleme yeni bir model klasörü oluşturur. Eskileri silmek için:

```bash
python -m stockforecast models list
python -m stockforecast models prune --keep 3
```

`--yes` olmadan sadece neyin silineceğini listeler. Silmek için:

```bash
python -m stockforecast models prune --keep 3 --yes
```

Güncel model ve henüz puanlanmamış tahminlerin modeli asla silinmez.
Güncelleme hiçbir zaman kendiliğinden model silmez.
