# İşletim

## Otomatik işler

- Windows Görev Zamanlayıcısı fikstür ve sonuçları her gün 04:07'de yeniler.
- Windows IdDaa oran işi 00:17'den başlayarak iki saatte bir çalışır (son
  çalışma 22:17). Sunucu kapalı veya internetsizse bu işler çalışamaz.
- GitHub Actions `Match statistics sync` iş akışı her gün 01:07 UTC'de
  (Türkiye saatiyle 04:07) çalışır. Fikstür, IdDaa oranı ve sonuç verisini
  günceller; bu, Windows işlerine ek bir yedek çalışmadır. İş akışı ayrıca
  GitHub Actions içinden elle başlatılabilir.
- `Eksik IdDaa oranlarını yenile` iş akışı iki saatte bir çalışır ve yalnızca
  henüz oran kaydı olmayan maçları kontrol eder. Böylece sonradan açılan
  marketler alınır; mevcut oran geçmişine yinelenen kayıt eklenmez. İş akışı
  Actions içinden elle de başlatılabilir.
- Gece AI işi bütün yakın fikstürlerin Poisson tahminlerini önbelleğe yazar,
  ancak AI yorumlarını yalnızca Türkiye saatine göre o gün oynanacak maçlar
  için üretir. Groq, NVIDIA NIM ve Google Gemini sırasıyla yedeklenir. Kota veya
  sağlayıcı hatası olursa tahminler korunur; eksik yorum sayısı Actions
  günlüğüne yazılır.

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

İki saatlik eksik oran işi `--allow-partial-retry` seçeneğini kullanır. Daha
önce oran kaydı olan maçları atlar; bültene yeni giren maçları, sonradan
fiyatlanan marketleri ve önceki çalışmada eşleşemeyen maçları tekrar kontrol
eder. İlk günlük eşitleme normal biçimde tam bülteni işler.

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
