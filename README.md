# Maç Merkezi

Maç Merkezi, Streamlit arayüzünde günlük futbol fikstürünü, IdDaa oranlarını,
geçmiş maç verilerini ve Poisson tabanlı maç tahminlerini gösterir. Tahminler ve
önceden hazırlanmış yapay zekâ yorumları Supabase önbelleğinden yüklenir; maç
kartını açarken AI isteği beklenmez.

Liglerin yanında İngiltere FA/EFL Kupaları, İspanya Copa del Rey, İtalya Coppa
Italia, Almanya DFB-Pokal, Türkiye Kupası, Hollanda KNVB Beker ve Belçika Kupası
ayrı organizasyonlar olarak izlenir. Fransa Kupası, Taça de Portugal ve Scottish
FA Cup fikstürleri API-Football'dan alınır; IdDaa futbol kataloğunda bulunmadıkları
için bu üç organizasyonda IdDaa oranı beklenmez.

Gece iş akışı tüm yakın tarihli maçların tahminlerini önbelleğe alır, ancak AI
yorumlarını yalnızca Türkiye saatine göre o gün oynanacak maçlar için üretir.
Diğer günlerin tahminleri kullanılabilir; bu maçların AI yorumları günlük AI
işine girmez. Sağlayıcı kotası veya geçici servis hatası bazı AI yorumlarını
engelleyebilir; temel model tahmini yine önbelleğe yazılır.

## Yerel çalıştırma

`.env` dosyasına uygulama ve veri erişimi için gereken ayarları ekleyin:

```dotenv
API_FOOTBALL_KEY=...
SUPABASE_URL=https://<project>.supabase.co
SUPABASE_ANON_KEY=...
SUPABASE_SERVICE_ROLE_KEY=...

# AI sağlayıcıları; en az bir anahtar gerekir, tümü isteğe bağlıdır.
GROQ_API_KEY=...
GROQ_MODEL=openai/gpt-oss-20b
NVIDIA_API_KEY=...
NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
GOOGLE_API_KEY=...
GOOGLE_MODEL=gemini-3.8-flash

TELEGRAM_BOT_TOKEN=...       # GitHub Actions rapor bildirimi
TELEGRAM_CHAT_ID=...         # GitHub Actions rapor bildirimi
ODDS_HISTORY_ALERT_ROWS=... # İsteğe bağlı satır sayısı uyarı eşiği
```

Telegram raporları GitHub Actions secrets içindeki `TELEGRAM_BOT_TOKEN` ve
`TELEGRAM_CHAT_ID` değerlerini kullanır.

Ardından:

```powershell
python -m pip install -r requirements.txt
streamlit run app/main.py
```

Arayüz Supabase anon anahtarıyla salt okunur maç verisi kullanır. Anonim AI
yorum geri bildirimi gönderildiğinde yalnızca oy ve seçilen sorun etiketleri
kaydedilir. Servis rolü ve AI API anahtarlarını herkese açık depoya koymayın.

## Otomatik AI ve veri güncellemesi

GitHub Actions `Günlük maç verileri ve analiz eşitleme` (`daily_update.yml`)
her gün Türkiye saatiyle **04.07'de** çalışır (`7 1 * * *`, UTC). İş akışı fikstürleri,
oranları, sonuçları, tahminleri ve bugünün AI yorumlarını
Supabase'e yazar. GitHub Actions'ta ayrıca `workflow_dispatch` ile elle
çalıştırma seçeneği vardır.

Sonuçlar dört saatte bir yenilenir (`17 */4 * * *` UTC; Türkiye saatiyle
03.17, 07.17, 11.17, 15.17, 19.17 ve 23.17). Kadro yenileme her gün
06.17'de ve 14.00'ten ertesi gün 01.30'a kadar yarım saatte bir çalışır.
Günlük iş akışı sağlık kontrolü 05.25, 06.25 ve 07.25'te eksik bir günlük
çalışmayı başlatmayı dener.

İş akışının çalışması için repository secrets altında şu değerleri tanımlayın:

- `API_FOOTBALL_KEY`
- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`
- AI sağlayıcılarından en az birinin anahtarı: `GROQ_API_KEY`, `NVIDIA_API_KEY`
  veya `GOOGLE_API_KEY`

Sağlayıcı sırası Groq, NVIDIA NIM ve Google Gemini şeklindedir. İsteklerde
sağlayıcıya özel kota ve zaman aşımı sınırları uygulanır. Bir sağlayıcı
başarısız olursa sıradaki denenir. Tümü başarısız olursa temel tahminler
korunur, eksik AI yorumları Actions çalışma günlüğünde raporlanır.

## Veri akışı

- API-Football fikstürleri, tamamlanan maç sonuçlarını ve desteklenen maç
  istatistiklerini sağlar.
- TFF'nin resmi fikstür sayfaları Türkiye 1. Lig ve 2. Lig'in son altı
  haftasındaki tamamlanmış skorları getirir; sonraki günlük çalışmalarda eski
  kayıtlar korunur. Bu liglerin maçları takım formuna dahil edilir.
- Günlük sonuç eşitlemesinden sonra Football-Data.co.uk CSV'leri yalnızca
  eşleşen tamamlanmış maçlardaki boş ilk yarı skoru, şut, isabetli şut ve korner
  alanlarını tamamlar. Lig/tarih/takım ve tam skor doğrulanmadan veri yazılmaz;
  her alan kendi kaynak etiketiyle izlenir. Eşleşmeyen ve belirsiz satırlar
  günlüklerde raporlanır. Güvenli önizleme için
  `python -m data_pipeline.fetch_football_data_uk --dry-run` çalıştırılabilir.
- Bütün yerel kupa fikstürleri API-Football'dan önümüzdeki yedi gün için alınır;
  IdDaa bülteni desteklediği maçları ve oranları bu fikstürlerle eşleştirir.
- IdDaa oranları yalnızca IdDaa futbol kataloğunda doğrulanan kupa maçlarında
  bulunur. Kaynağın kapsamadığı kupalara oran eklenmez.
- IdDaa günlük bültenindeki maçlar lig, takım adları ve başlama saatiyle
  uygulama fikstürlerine eşleştirilir; bulunan oranlar geçmişe eklenir.
- Günlük iş akışı yaklaşan maçların Poisson tahminlerini önbelleğe yazar; AI
  yorumlarını yalnızca İstanbul takvim günündeki maçlar için üretir.
- Kupon ekranı, seçilen gündeki önceden kaydedilmiş AI maç yorumlarından tek
  istekle dengeli ve karma iki kupon üretir. Yeni kupon üretmek için yetkili
  hesaba giriş gerekir; mevcut ve eski temkinli kuponlar herkese görünür.
  Kuponlar kaydedilir;
  tamamlanan maçların sonuçları günlük sonuç eşitlemesinde otomatik hesaplanır.
- Yeterli kupon/market örneği biriktiğinde toplu tutma oranı sonraki AI kupon
  isteğine değerlendirme bağlamı olarak verilir; model ağırlıkları otomatik eğitilmez.
- Oranlar AI yorumu yazıldıktan sonra değişmişse yorum görünmeye devam eder.
  İlgili AI seçimleri, eski oranlara dayandığı uyarısıyla gösterilir.
- Eşleşmeyen hedef maç varsa çekim kısmi başarısızlık koduyla biter ve görev
  günlüklerinde sayıları gösterir. Kaydedilmiş maçların tekrar yazılmaması
  için rutin çalıştırmada kısmi sonuç yeniden denenmez. Eşleştirme düzeltmesi
  sonrası eksik event'leri tamamlamak için `python -m
  data_pipeline.fetch_iddaa_odds --date YYYY-MM-DD --allow-partial-retry`
  kullanılabilir.
- Oranlar yalnızca IdDaa'nın sunduğu maç ve market kapsamı için gösterilir.
  Kaynakta bulunmayan veya güvenli biçimde eşleştirilemeyen bir maçın oranı
  uydurulmaz.

Windows tarafındaki zamanlanmış görevler, hata takibi ve veri saklama ayrıntıları
[`OPERATIONS.md`](OPERATIONS.md) dosyasındadır.

## Supabase Auth ve VS Code MCP

Uygulamanın kenar çubuğunda e-posta/parola ile giriş veya hesap oluşturma
alanı bulunur. E-posta doğrulaması Supabase projesinde açıksa, doğrulama
bağlantısını açtıktan sonra giriş yapın. Erişim belirteci yalnızca Streamlit'in sunucu
oturumunda tutulur. Tarayıcıdaki 7 günlük çerez yenileme belirtecini ve
kullanıcı kimliğini taşır (`Secure`, `SameSite=Strict`). Parola kaydedilmez.
Ortak maç ekranları giriş yapılmadan kullanılabilir.

Supabase Dashboard'da **Authentication → Sessions → Refresh Token Rotation**
açık olmalıdır. Uygulama girişte ve başarılı yenilemede çerezi günceller.
Başka bir sekmenin yenilediği çerezin üzerine eski bilgileri yazmaz.
Geçici servis hatalarında çerez korunur ve 30 saniye sonra ilk etkileşimde
yenileme tekrar denenir. Geçersiz oturumda yeniden giriş gerekir.

Giriş yapan kullanıcılarla RLS kapsamlı PostgREST çağrısı gerektiğinde
`app.components.data.get_authenticated_db()` kullanılmalıdır. Kullanıcı
belirteci içeren bu istemci önbelleğe alınmamalıdır; mevcut herkese açık veri
çağrıları `get_db()` üzerinden salt okunur kalır.

Proje kökündeki `.mcp.json`, Supabase MCP'yi bu projeyle sınırlar,
`read_only=true` kullanır ve yalnızca tablo/uzantı/migration listeleme, salt
okunur SQL ve Supabase dokümantasyonu araçlarını etkinleştirir. OAuth oturumu
kuruluş çapında daha geniş izin isteyebileceğinden, bu yapılandırma yerine
`SUPABASE_ACCESS_TOKEN` ortam değişkeninde tutulan kapsamı dar bir Supabase
PAT'i kullanır. Token'ı Supabase Dashboard'da oluştururken yalnızca bu projeyi,
`Database: Read only` ve MCP migration listesini kullanmak için `Migrations:
Read only` izinlerini seçin. Hiçbir `Read and write` izni veya başka proje seçmeyin.
Token'ı sohbete ya da `.mcp.json` dosyasına yapıştırmayın; ortam değişkenini
oluşturduktan sonra VS Code'u tamamen kapatıp yeniden açın ve Supabase MCP'yi
başlatın. PAT kullanmak istemiyorsanız bağlantıyı başlatmayın; geniş izinli OAuth
onayını vermeyin.
Supabase Auth e-posta doğrulama bağlantısının uygulamanın doğru adresine
dönmesi için Supabase Dashboard → Authentication → URL Configuration
bölümünde Site URL ve Redirect URLs değerlerini yerel geliştirme adresine
(`http://localhost:8501`) ve kullanılıyorsa dağıtım adresine göre ayarlayın.

## Geliştirici aracı: Reverse API Engineer

[Reverse API Engineer](https://github.com/kalil0321/reverse-api-engineer), bir web
sitesinin ağ trafiğinden API istemcisi üretir. Yalnızca geliştirme sırasında
kullanılır; uygulamanın ve GitHub Actions işlerinin bağımlılığı değildir. Bu
yüzden `requirements.txt` dosyasına eklenmez, ayrı bir ortama kurulur:

```powershell
uv tool install "reverse-api-engineer[manual]==0.19.0"
uvx --from "playwright>=1.64.1" playwright install chromium
reverse-api-engineer
```

Açılan ekranda `Shift+Tab` ile `manual` modu seçin ve ne çekmek istediğinizi
yazın. Varsayılan arka uç Claude'dur ve Claude hesabı veya API anahtarı ister.

Kurallar:

- HAR kayıtlarını ve `.env` dosyalarını depoya eklemeyin.
- Kayıt sırasında kişisel hesabınızla oturum açmayın; trafik modele gönderilir.
- Üretilen kodu incelemeden `data_pipeline/` altına taşımayın. İstekler
  `data_pipeline/api_client.py` gibi zaman aşımı, yeniden deneme ve hata
  yönetimi kullanmalıdır.
- Hedef sitenin kullanım koşullarının otomatik erişime izin verdiğini kontrol edin.
