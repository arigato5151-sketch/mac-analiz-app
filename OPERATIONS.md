# İşletim

## Otomatik işler

- Windows Görev Zamanlayıcısı fikstürleri, IdDaa oranlarını, sonuçları ve maç
  tahminleri/AI yorum önbelleğini her gün 04:07'de yeniler. AI sağlayıcı
  anahtarlarından en az biri yerel `.env` dosyasında bulunmalıdır.
- Windows IdDaa oran işi 00:17'den başlayarak iki saatte bir çalışır (son
  çalışma 22:17). Sunucu kapalı veya internetsizse bu işler çalışamaz.
- GitHub Actions `Günlük maç verileri ve analiz eşitleme`
  (`daily_update.yml`, `7 1 * * *` UTC) her gün Türkiye saatiyle 04:07'de
  çalışır. Fikstür, IdDaa oranı, sonuç ve analiz verisini
  günceller; bu, Windows işlerine ek bir yedek çalışmadır. İş akışı ayrıca
  GitHub Actions içinden elle başlatılabilir.
- `Günlük iş akışı sağlık kontrolü` (`daily_update_watchdog.yml`,
  `22 1-20 * * *` UTC) 04:22–23:22 Türkiye saatleri arasında saatte bir günlük
  akış kaydını kontrol eder. Türkiye takvim gününde zamanlanmış ya da elle
  başlatılmış bir günlük çalışma yoksa `daily_update.yml` yedek olarak
  başlatılır; sonraki kontroller bu çalışmayı görüp yinelenen tetiklemeyi önler.
  Bu kontrol yalnızca hiç başlamamış akışları toparlar; başlamış fakat adım
  hatasıyla bitmiş işleri yeniden denemez. GitHub Actions izinlerinde
  `actions: write` bu yedek tetikleme için gereklidir.
- Sonuç güncelleme (`results_sync.yml`, `17 */4 * * *` UTC) Türkiye saatiyle
  03:17, 07:17, 11:17, 15:17, 19:17 ve 23:17'de çalışır.
- Kadro ve AI yenileme (`lineup_sync.yml`) her gün 06:17'de
  (`17 3 * * *` UTC), ayrıca kadro sorgusu 14:00'ten ertesi gün 01:30'a kadar
  yarım saatte bir (`*/30 11-22 * * *` UTC) çalışır. AI analiz adımı yalnızca
  günlük 06:17 tetiklemesinde çalışır; diğer tetiklemeler kadro yeniler.
- AI önbellek işi bütün yakın fikstürlerin Poisson tahminlerini önbelleğe yazar,
  ancak AI yorumlarını yalnızca Türkiye saatine göre o gün oynanacak maçlar
  için üretir. Groq, NVIDIA NIM ve Google Gemini sırasıyla yedeklenir. Kota veya
  sağlayıcı hatası olursa tahminler korunur; eksik yorum sayısı Actions
  günlüğüne yazılır.

## Kupon üretimi

Yeni kupon isteği dengeli ve karma olmak üzere iki kupon kaydeder. Yeni üretim,
056 migration'ından sonra allowlist'e eklenen ve giriş yapmış kullanıcılarla
sınırlıdır. Önceden kaydedilmiş kuponlar ve eski temkinli kuponlar herkese açık
okunmaya devam eder. İlk üretici hesabını ekleme SQL'i ve migration sırası
`db/migrations/README.md` içindedir.

GitHub Actions secrets alanında `API_FOOTBALL_KEY`, `SUPABASE_URL`,
`SUPABASE_SERVICE_ROLE_KEY` ve AI sağlayıcılarından en az birinin anahtarı
(`GROQ_API_KEY`, `NVIDIA_API_KEY` veya `GOOGLE_API_KEY`) tanımlı olmalıdır.
Streamlit arayüzünde `SUPABASE_URL` ile `SUPABASE_ANON_KEY` gerekir; AI
anahtarlarını arayüzde kullanmak zorunlu değildir.

Her GitHub Actions iş akışının sonunda Telegram'a çalışma raporu gönderilir.
Başarılı raporda adımların durumu ve iş özeti; başarısız raporda başarısız adım
ve Actions günlüğünden hata satırları ile çalıştırma bağlantısı yer alır.
`TELEGRAM_BOT_TOKEN` ve `TELEGRAM_CHAT_ID` değerlerini GitHub repository
secrets alanına ekleyin. Bu secrets tanımlı değilse bildirim gönderilmez.
Windows sunucusundaki işler GitHub Actions Telegram raporuna dahil değildir.
`ODDS_HISTORY_ALERT_ROWS` varsayılan olarak 100.000 satırdır; Windows `.env`
dosyasına veya GitHub repository variable alanına farklı eşik yazılabilir. Eşik
aşılınca Telegram uyarısı gönderilir, her çalışmada toplam satır sayısı da
raporlanır.

Günlük iş ayrıca şu andan sonraki 7 günün planlanmış maçlarını, IdDaa oranı
kapsamını ve son oran kaydının yaşını raporlar. Windows günlüklerinde ve GitHub
Actions çalışma özetinde bu değerler görünür; kapsam raporu veri değiştirmez.

## Oran kapsamı ve hata takibi

Oran çekici IdDaa karşılaşmalarını lig, normalize edilmiş/alias takım adları ve
başlama saatiyle eşleştirir. Takım adlarından biri doğrudan eşleşmediğinde,
diğer takım aynıysa, ev/deplasman yönü değişmemişse, ad farkı makul bir sağlayıcı
varyantıysa, başlama saatleri 30 dakika içindeyse ve tam olarak bir aday
fikstür varsa bağlamsal eşleştirme yapar; bu eşleşme günlükte ayrıca görünür.
Aynı koşullarda birden fazla aday kalırsa sistem tahmin yürütmez ve eşleşmeyi
inceleme için raporlar. Bir hedef maç eşleşmezse çekim kısmi başarısız olarak
raporlanır ve sıfırdan farklı çıkış kodu döndürür. Eşleşen maçların oranları
kaydedilmiş olur; aynı çalışmada otomatik tekrar yapılmaz, çünkü bu oran
geçmişine yinelenen anlık kayıtlar ekler. Sonraki zamanlanmış çekim yeniden
eşleşme deneyebilir.

Windows günlükleri `logs/local_scheduler` altındadır. `PIPELINE FAILED` veya
eşleşmeyen maç uyarılarını inceleyin; lig, takım ve saat bilgileri eşleşme
sorununu teşhis etmek için yazılır. GitHub yedeği başarısızsa Actions çalışma
günlüğünü veya çalışmanın özetindeki eşleşme tablosunu açın. Arayüz seçili gün
için oranı olmayan maç sayısını ve en son kayıt zamanını gösterir; gerekirse
“Verileri şimdi yenile” ile önbelleği temizleyip veriyi yeniden alabilirsiniz.
IdDaa kataloğunda bulunmayan ligler için oran gelmemesi kaynak kapsamı olabilir;
bu durum takım adı alias'ı eklemekle çözülmez.

İzlenen yerel kupa organizasyonları İngiltere FA Cup ve EFL Cup, İspanya Copa
del Rey, İtalya Coppa Italia, Almanya DFB-Pokal, Türkiye Kupası, Hollanda KNVB
Beker ve Belçika Kupasıdır. Eşlemeler API-Football ve IdDaa kataloglarındaki
organizasyon kimliklerine dayanır. Tüm yerel kupa fikstürleri API-Football'dan
yedi günlük ufukla alınır; IdDaa bülteni desteklediği maçları ve oranları bu
fikstürlerle eşleştirir. Fransa Kupası, Taça de Portugal ve Scottish FA Cup
IdDaa futbol kataloğunda bulunmadığından bu üç organizasyonda IdDaa oranı
beklenmez.

HTTP süre günlükleri istek parametrelerini, yanıt gövdelerini veya kimlik bilgilerini
yazmaz. Supabase kayıtlarında yöntem, tablo, süre ve dönen satır sayısı; API-Football
iş özetlerinde mantıksal istek/hata sayısı ve son istek süresi görünür. HTTP
adaptörünün kendi tekrarları bir mantıksal API-Football çağrısının içinde kalır.

## Veri saklama

`odds_quote_history` her başarılı çekimden yeni bir oran anlık kaydı tutar.
Her veri işinde satır sayısı tabloyu indirmeden okunur ve Windows günlüğü / GitHub
çalışma özeti içine yazılır. Eski kayıtları otomatik silen bir politika yoktur;
geçmiş oran verisini korumak için otomatik temizlik yapılmaz. Saklama süresi
belirlenmeden veri silme eklemeyin.

Tahmin ekranı lig geçmişinin erken bölümünde seçilen form ağırlığını daha sonraki
ayrı maç diliminde 1X2, 2.5 üst ve karşılıklı gol var için log-loss, Brier skoru
ve 10 dilimli kalibrasyon hatasıyla ölçer; sabit ağırlık karşılaştırmasını ve
örnek sayısını da gösterir. Bu, geçmişteki zaman sıralı değerlendirmedir; canlı
tahmin performansının kaydı değildir ve gelecekte başarıyı garanti etmez.
