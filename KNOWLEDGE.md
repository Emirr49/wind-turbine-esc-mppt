# KON 447 Dönem Projesi — Sözlü ve Sunum Hazırlık Rehberi (`KNOWLEDGE.md`)

> **Not:** Bu dosya grup üyelerinin projeyi uçtan uca hızlıca kavraması ve sözlüde her soruya rahatça cevap verebilmesi için teslim klasörünün (`term_project/`) **bir üst dizinine** kaydedilmiştir (teslim zip'ine yanlışlıkla girmemesi için).

---

## 1. Projenin 30 Saniyelik Özeti (Büyük Resim)

- **Sistem:** 5 MW gücünde dev bir rüzgar türbini (**NREL 5-MW**, kanat yarıçapı $R = 63\text{ m}$, dişli kutusu $N = 97$).
- **Çalışma Bölgesi (Region II):** Rüzgar hızı nominal değerin ($11.4\text{ m/s}$) altındayken kanat açısı sabit tutulur ($\beta = 0^\circ$) ve tek amacımız **rüzgardan çekilebilecek maksimum gücü çekmektir (MPPT)**.
- **Sorun:** Sanayide kullanılan klasik kontrolcü (**OTC — Optimal Torque Control**), türbin ilk kurulduğunda hesaplanan sabit bir $K_{\text{nom}}$ kazancıyla $T_g = K_{\text{nom}} \omega_g^2$ torku uygular. Ama zamanla kanatlar **buzlanır, aşınır veya kirlenir**; böylece türbinin aerodinamik güç eğrisi $C_p(\lambda)$ değişir. Sabit $K_{\text{nom}}$ artık yanlış devirde çalıştırdığı için sürekli enerji kaybeder.
- **Bizim Çözümümüz (2 Aşamalı):**
  1. **Veri Odaklı Modelleme:** Önce gürültülü veriden kendi yazdığımız **Polinom En Küçük Kareler (Least-Squares)** algoritması ve **Train / Validation / Test (%60/%20/%20)** ayrımıyla nominal $C_p(\lambda)$ eğrisini öğrendik ($d^* = 6$).
  2. **Adaptif Kontrol (ESC — Extremum-Seeking Control):** Kanat bozulduğunda yeni $C_p(\lambda)$ eğrisini veya optimum noktayı ($\lambda_{\text{opt}}, C_{p,\max}, K^*$) **hiç bilmeyen**, sadece sensör ölçümlerine bakarak $K$ kazancını gerçek zamanlı güncelleyip tepe gücü bulan bir **Pertürbasyon Tabanlı ESC** tasarladık.

---

## 2. Fiziksel Sistem Nasıl Çalışıyor? (`src/plant.py`)

Türbini tek kütleli (one-mass) dönen bir şaft olarak modelliyoruz:
$$J \dot{\omega} = T_{\text{aero}}(\omega, v) - N T_g$$
- $\omega$: Rotorun dönme hızı [rad/s] (yavaş taraf, $6.9\text{–}12.1\text{ rpm}$ arası).
- $\omega_g = N \omega$: Jeneratör şaft hızı ($N = 97$ kat hızlı döner).
- $J = 4.047 \times 10^7\text{ kg}\cdot\text{m}^2$: Rotor + dişli kutusu üzerinden rotor tarafına indirgenmiş toplam atalet ($I_{\text{rotor}} + N^2 I_{\text{gen}}$). Çok ağır bir kütle olduğu için hızı aniden değişemez.
- **Uç Hız Oranı (Tip-Speed Ratio — TSR):**
  $$\lambda = \frac{\omega R}{v}$$
  Kanat ucunun çizgisel hızının rüzgar hızına oranıdır. Türbinin verimi $C_p(\lambda)$ sadece bu orana bağlıdır!
  - Rüzgardan çekilen mekanik güç: $P_{\text{aero}} = \frac{1}{2}\rho \pi R^2 v^3 C_p(\lambda)$.
  - Şebekeye verilen elektriksel güç: $P_e = \eta_g N T_g \omega$ ($\eta_g = 0.944$ jeneratör verimi).

### Klasik OTC ($T_g = K \omega_g^2$) Nereden Geliyor?
Eğer $C_p(\lambda)$ eğrisinin tepesinin $\lambda_{\text{opt}}$ olduğunu biliyorsak, $\omega$'nın rüzgar değiştikçe hep $\lambda = \lambda_{\text{opt}}$ oranını koruması için denge anında ($N T_g = T_{\text{aero}}$) $v = \omega R / \lambda_{\text{opt}}$ yerine koyulursa:
$$T_g = K_{\text{opt}} \omega_g^2, \qquad K_{\text{opt}} = \frac{\rho \pi R^5 C_{p,\max}}{2 N^3 \lambda_{\text{opt}}^3}$$
çıkar.
- **Avantajı:** Rüzgar hızını ölçmeden bile karesel yasa sayesinde rüzgar hızlandıkça torku artırıp $\lambda_{\text{opt}}$'u korur.
- **Zaafı:** Kanat aşınıp gerçek $\lambda_{\text{opt}}$ veya $C_{p,\max}$ değişirse $K_{\text{opt}}$ formülü geçersiz kalır! İşte ESC bu $K$ sayısını canlı olarak ayarlar.

---

## 3. Veri Odaklı Modelleme ve Model Seçimi (`src/cp_models.py`)

Ödev föyünün en önemli kurallarından biri: *"Hazır toolbox kullanmayın, kendi regresyonunuzu yazın, Train/Val/Test ayırın, veri sızıntısı yapmayın, hem one-step hem free-run doğrulayın."*

1. **Veri Üretimi ve 60/20/20 Ayrımı:**
   - NREL 5-MW tablosunun $\beta = 0^\circ$ diliminden $\lambda \in [2.0, 14.5]$ aralığında $\sigma = 0.008$ Gauss gürültülü $60$ ölçüm noktası ürettik.
   - Rastgele karıştırıp **36 Eğitim (%60)**, **12 Doğrulama (%20)**, **12 Test (%20)** olarak böldük.
2. **Veri Sızıntısını (Data Leakage) Nasıl Önledik?**
   - Yüksek dereceli polinomlarda sayısal kararsızlık ($14^{10}$ gibi dev sayılar) olmasın diye girişi standartlaştırdık: $z = (\lambda - \mu_{\text{tr}}) / \sigma_{\text{tr}}$.
   - Buradaki ortalama $\mu_{\text{tr}}$ ve standart sapma $\sigma_{\text{tr}}$ **sadece Eğitim (Train) setinden** hesaplandı; Validation ve Test setlerine aynı sayılar uygulandı.
3. **Kendi Yazdığımız En Küçük Kareler (Normal Denklemler):**
   - Vandermonde matrisi $\mathbf{\Phi} = [1, z, z^2, \dots, z^d]$ kurup doğrudan $(\mathbf{\Phi}^\top \mathbf{\Phi})\mathbf{w} = \mathbf{\Phi}^\top \mathbf{y}$ doğrusal denklem sistemini çözdük (`np.linalg.solve`).
4. **Neden $d^* = 6$ Seçildi? (Bias–Variance Trade-off — Figür 1a):**
   - $d = 2, 3, 4$: Eğrinin asimetrik tepesini yakalayamadı (**Underfitting**, yüksek hata).
   - $d = 6$: Validation RMSE **en düşük değerini ($0.00583$)** aldı! (Test $R^2 = 0.9966$, bulunan tepe $\hat{\lambda}_{\text{opt}} = 7.64$, $K_{\text{nom}} = 2.206$).
   - $d \ge 8$: Train hatası düşmeye devam ederken Validation ve Test hatası tekrar yükseldi (**Overfitting**).
5. **One-Step vs. 600-s Free-Run Doğrulama (Figür 2 — Hoca Kesin Sorar!):**
   - Öğrendiğimiz $d^* = 6$ polinomunu türbin diferansiyel denklemine koyup **hiç görmediği 600 saniyelik türbülanslı bir test senaryosunda** denedik:
     - **One-Step (Tek Adım):** Her adımda gerçek ölçülen $\omega(t_k)$'yı verip $0.05\text{ s}$ sonrasını tahmin ettirdik ($\text{RMSE} = 0.00013\text{ rpm}$).
     - **Free-Run (Serbest Koşu):** Sadece $t=0$ anındaki başlangıç hızını verdik; 600 saniye (12,000 adım) boyunca gerçek hızı **bir daha hiç göstermedik**, model kendi tahmin ettiği $\hat{\omega}(t_k)$'yı kendi içine geri besledi! Hata birikmedi ve **Free-Run RMSE $= 0.036\text{ rpm}$ ($R^2 = 0.9996$)** çıktı.

---

## 4. Rüzgar Profilleri ve Kısıtlar (`src/wind.py` & `src/plant.py`)

- **3 Rüzgar Senaryosu:**
  1. **Step (Basamak):** $250.\text{ saniyede } 7.4 \to 8.8\text{ m/s}$.
  2. **Ramp (Rampa):** $120\text{–}1000\text{ s}$ arasında doğrusal $7.4 \to 9.0\text{ m/s}$.
  3. **Kaimal Türbülanslı Rüzgar:** IEC 61400-1 standardındaki Kaimal güç spektral yoğunluğu (PSD) formülünden rastgele fazlı **Ters FFT (`irfft`)** ile kendimiz ürettik ($\bar{v} = 8.2\text{ m/s}$, türbülans şiddeti $\text{TI} = \%10$, uzunluk ölçeği $L_u = 340.2\text{ m}$). Ürettiğimiz sinyalin Welch PSD'sinin teorik eğriyle birebir örtüştüğünü **Figür 3b**'de doğruladık.
- **3 Belirsizlik (Kanat Bozulması) Seviyesi:**
  - `none`: Bozulma yok ($K^* = 2.206$).
  - `moderate`: Aşınma / pitch kayması ($\lambda^*$ sağa kaydı $8.25$, tepe $\%8$ düştü $\implies$ gerçek $K^* = 1.611$, yani **$-\%27$ azaldı**).
  - `large`: Ağır buzlanma / kirlenme ($\lambda^*$ sola kaydı $6.27$, tepe $\%18$ düştü ve dikleşti $\implies$ gerçek $K^* = 3.281$, yani **$+\%49$ arttı**).
- **Fiziksel Kısıtlar (Her adımda denetleniyor):**
  - Maksimum tork: $0 \le T_g \le 47.4\text{ kN}\cdot\text{m}$
  - Maksimum tork değişim hızı: $|\dot{T}_g| \le 15\text{ kN}\cdot\text{m/s}$
  - Region II rotor hız bandı: $6.9 \le \omega \le 12.1\text{ rpm}$
- **Sayısal Çözücü:** Kendi yazdığımız **4. Derece Runge–Kutta (RK4)** integratörü, örnekleme adımı $\Delta t = 0.05\text{ s}$ ($20\text{ Hz}$), toplam süre $T = 1200\text{ s}$ (20 dakika).

---

## 5. Kontrolcünün Kalbi: ESC Nasıl Çalışıyor ve Hangi 4 Mühendislik Sorununu Çözdük? (`src/controllers.py`)

### Klasik ESC'nin Temel Mantığı (Figür 4 Blok Diyagramı)
Tepe noktasını bilmediğimiz bir eğrinin maksimumunu bulmak için:
1. **Dither (Küçük Sinüs Yoklaması) Ekle:** $K_{\text{cmd}}(t) = \hat{K}(t) + a \sin(\omega_d t)$ ile kazancı hafifçe sağa sola salla ($a = 0.08$, $\omega_d = 0.24\text{ rad/s}$, periyot $\approx 26\text{ s}$).
2. **Yüksek Geçiren Filtre (HPF):** Amaç fonksiyonunun ortalama (DC) değerini at, sadece sinüs yoklamasının yarattığı salınımı geçir ($H_{\text{HP}}(s) = \frac{s}{s + \omega_h}$).
3. **Demodülasyon (Çarpma):** Çıkışı aynı frekanstaki sinüsle çarp: $\xi(t) = y_{\text{hp}}(t) \frac{2}{a}\sin(\omega_d t - \phi)$.
   - Eğer tepenin **solundaysak** ($K$ artınca güç artıyorsa), çıkış sinüsüyle giriş sinüsü **aynı fazdadır** ($\sin^2 \ge 0 \implies$ pozitif ortalama $\implies \hat{K}$ artar).
   - Eğer tepenin **sağındaysak** ($K$ artınca güç azalıyorsa), çıkış **ters fazdadır** ($-\sin^2 \le 0 \implies$ negatif ortalama $\implies \hat{K}$ azalır).
   - Tam **tepedeysek** eğim sıfırdır, ortalama sıfır olur ve $\hat{K}$ orada durur!
4. **Alçak Geçiren Filtre (LPF) + İntegratör:** $2\omega_d$ harmoniklerini temizleyip eğimi integre ederek $\hat{K}(t)$'yı günceller ($\dot{\hat{K}} = k \xi_{\text{lp}}$).

---

### Sözlüde Bizi Farklı Kılacak 4 Kritik Mühendislik Dokunuşu

#### 1) Hız Sensörü Alçak Geçiren Filtresi ($\tau_\omega = 0.30\text{ s}$) — Figür 8b
- **Sorun:** Tork yasası $T_g = K (N \omega_m)^2$ hızın **karesini** alır ve $N^2 = 97^2 = 9409$ ile çarpar! Hız sensöründe yüksek gürültü ($\sigma_\omega = 0.01\text{ rad/s}$) olduğunda tork komutu her $0.05\text{ s}$'de çılgınca zıplar ve zamanın **%17.4'ünde** aktüatör hız sınırına ($15\text{ kN}\cdot\text{m/s}$) çarpar.
- **Çözüm:** Ölçülen hıza 1. derece alçak geçiren filtre ($\tau_\omega = 0.30\text{ s}$) koyduk. Tork değişim standart sapması **9 kat düştü** ($9323 \to 1223\text{ N}\cdot\text{m/s}$) ve tork hız ihlalleri tüm simülasyonlarda **%0.0'a indi**!

#### 2) Rotor Kinetik Enerji Sızıntısı (Inertial Feedthrough) Tuzağı
- **Sorun:** ESC'ye amaç fonksiyonu olarak doğrudan elektrik gücünü ($P_e$) verirsek büyük bir fiziksel tuzak oluşur! $K$'yı artırdığımız anda jeneratör frenleme torku artar, $40\text{ bin ton}\cdot\text{m}^2$ ataletli rotor yavaşlarken **içinde depolanmış kinetik enerjiyi ($E_k = \frac{1}{2}J\omega^2$) elektrik gücüne aktarır**. Yani aerodinamik verim düşse bile $P_e$ anlık olarak artar! Matematiksel olarak optimum noktada bile:
  $$\frac{\delta P_e(s)}{\delta K(s)}\Bigg|_{K^*} = \eta_g N^3 \omega_0^3 \frac{\tau_r s}{\tau_r s + 1} \neq 0 \quad (s = j\omega_d\text{ için pozitif!})$$
  Bu yüzden saf $P_e$ kullanan ESC her zaman gerçek optimumun **üstüne sapar**.
- **Çözüm:** Enerji korunumu $P_{\text{aero}} = \frac{P_e}{\eta_g} + \frac{d}{dt}(\frac{1}{2}J\omega^2)$ olduğundan, hem ölçülen güce hem kinetik enerjiye aynı 1. derece geriye-fark (backward-Euler) filtresini $F(s) = \frac{1}{\tau_f s + 1}$ ($\tau_f = 1.5\text{ s}$) uygulayarak gerçek aerodinamik gücü hiçbir $C_p$ modeli kullanmadan kestirdik:
  $$\hat{P}_{\text{aero}} = F(s)\!\left[\frac{P_m}{\eta_g}\right] + \frac{E_k - F(s)[E_k]}{\tau_f}$$

#### 3) Türbülans ve İz (Wake) Kalibrasyon Hatasına Duyarsız Logaritmik İndeks
- **Sorun:** Türbülanslı rüzgarda güç $v(t)^3$ ile değiştiği için rüzgar sağanakları dither sinyalinden katbekat büyüktür. Türbinin üstündeki (rotor arkasındaki) nacelle anemometresi ise rüzgar gölgesinde kaldığı için rüzgarı **bilinmeyen bir oranda eksik ölçer** ($v_{\text{nac}} = \kappa_{\text{wake}} v$, simülasyonda $\kappa_{\text{wake}} = 0.88$, yani **$-\%12$ kalibrasyon hatası** + gürültü!). Bu yüzden bu sensörle doğrudan $\lambda = \omega R / v$ hesaplanamaz.
- **Çözüm:** Logaritma aldık!
  $$y(t) = \ln \hat{P}_{\text{aero}}(t) - 3 \ln \hat{v}_{\text{nac},f}(t) = \underbrace{\ln\!\left(\frac{\rho \pi R^2}{2 \kappa_{\text{wake}}^3}\right)}_{\text{Sabit Sayı } (C_0)} + \ln C_p(\lambda(t))$$
  Logaritma çarpımı toplama çevirdiği için **bilinmeyen hava yoğunluğu $\rho$ da, bilinmeyen $-\%12$'lik anemometre hatası $\kappa_{\text{wake}}$ de sabit bir DC sayıya ($C_0$) dönüşür!** Hemen arkasındaki Yüksek Geçiren Filtre (HPF) tüm sabit sayıları sıfırladığı için ($\text{HPF}[C_0] = 0$), kontrolcümüz anemometre kalibrasyon hatasından **%100 etkilenmez**, ama zamanla değişen $3\ln v(t)$ rüzgar türbülansını birbirinden çıkarıp yok eder!

#### 4) Bode Faz Telafisi ($\phi = 0.903\text{ rad} = 51.7^\circ$)
- **Sorun:** Biz $K$'ya $\sin(\omega_d t)$ verdiğimizde yanıt sistemin ataletinden ve filtrelerden geçerken faz gecikmesine uğrar. Eğer faz telafisi $\phi$ koymazsak demodülasyon verimi $\cos(\phi)$ kadar düşer hatta işaret değiştirebilir.
- **Çözüm:** Deneme-yanılma yapmak yerine Kontrol Sistemleri dersindeki Bode faz formülünden analitik hesapladık (`compute_esc_phase`):
  - Rotor mekanik zaman sabiti gecikmesi ($\tau_r = \frac{J}{3 N^3 K^* \omega_0} \approx 6.7\text{ s}$): $+\arctan(\omega_d \tau_r)$
  - Eşleşmiş kestirim filtresi gecikmesi ($\tau_f = 1.5\text{ s}$): $+\arctan(\omega_d \tau_f)$
  - Yüksek geçiren filtre faz ilerlemesi ($\omega_h = 0.12\text{ rad/s}$): $-\arctan(\omega_h / \omega_d)$
  $$\phi = \arctan(0.24 \times 6.7) + \arctan(0.24 \times 1.5) - \arctan(0.12 / 0.24) = 0.903\text{ rad } (51.7^\circ)$$

---

## 6. Simülasyon Sonuçlarını Nasıl Okuyacağız?

| Rüzgar Tipi | Kanat Bozulması | OTC Kaybı | ESC Kaybı | OTC'ye Göre ESC Kazancı | Gerçek $K^*$ | ESC'nin Bulduğu $\hat{K}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Step** | `none` (%0) | %0.27 | %0.81 | -%0.54 *(dither maliyeti)* | 2.206 | 1.747 |
| **Step** | `moderate` | %3.01 | %1.12 | **+%1.95** | 1.611 | 1.384 |
| **Step** | `large` | %3.70 | %1.61 | **+%2.16** | 3.281 | 2.654 |
| **Ramp** | `moderate` | %3.06 | %1.26 | **+%1.85** | 1.611 | 1.384 |
| **Ramp** | `large` | %3.74 | %1.68 | **+%2.13** | 3.281 | 2.651 |
| **Kaimal Türbülans** | `none` (%0) | %0.45 | %0.74 | -%0.30 *(dither maliyeti)* | 2.206 | 1.952 |
| **Kaimal Türbülans** | `moderate` | %3.69 | %1.26 | **+%2.52** | 1.611 | **1.598** |
| **Kaimal Türbülans** | `large` | %3.64 | %1.33 | **+%2.40** | 3.281 | **2.939** |

**Sözlüde Vurgulanacak 3 Net Yorum:**
1. **Her Senaryoda Doğru Yön:** ESC, `moderate` bozulmada kazancı aşağı ($2.21 \to 1.38\text{–}1.60$), `large` bozulmada ise yukarı ($2.21 \to 2.65\text{–}2.94$) doğru çekerek tüm rüzgar tiplerinde (`step`, `ramp` ve zorlu `Kaimal türbülans` dahil!) **`+%1.85` ile `+%2.52`** arasında daha fazla elektrik üretmiştir.
2. **Sıfır Bozulmada Neden `-%0.3` / `-%0.5` Fark Var?** Çünkü kanat hiç bozulmamışsa OTC zaten tam tepede durur; ESC ise tepeyi aramak için sürekli $a \sin(\omega_d t)$ sinüsüyle sistemi hafifçe yokladığından yarım puanlık doğal bir "arama maliyeti (probing loss)" öder.
3. **`moderate` Senaryoda Görünen `%5–%13` Hız Sınırı Aşımı Nedir?** `moderate` bozulmada gerçek $\lambda^* = 8.25$ daha yüksek olduğu için rüzgar $9\text{ m/s}$'ye çıktığında rotor hızı anlık olarak Region II tavanı olan $12.1\text{ rpm}$'i hafifçe geçer ($\sim 12.3\text{ rpm}$). Gerçek bir türbinde $12.1\text{ rpm}$'de **Region 2.5 / Region 3 kanat açısı (pitch) kontrolcüsü** devreye girip hızı sınırlar; bizim kapsamımız sadece sabit açılı ($\beta = 0^\circ$) Region II olduğu için bunu dürüstçe kısıt metriğinde raporladık.
4. **Kararlılık (Stability) Uyarısı:** Ödev föyü gereği *"Simülasyon sonuçlarımız kapalı çevrim başarımını göstermektedir; ancak yalnızca simülasyon sonuçlarından teorik bir kararlılık garantisi iddia edilmemektedir"* cümlesini hem raporda hem slaytta açıkça söylüyoruz.

---

## 7. Kod Klasörü Haritası (Hoca Kod Açarsa Nereyi Göstereceğiz?)

- `data/Cp_Ct_Cq.NREL5MW.txt`: NREL 5-MW resmi aerodinamik veri tablosu.
- `src/cp_models.py`: 60/20/20 veri bölme (`generate_cp_dataset`), sıfırdan Polinom En Küçük Kareler (`fit_polynomial_ridge`) ve model derecesi seçimi (`select_and_fit_nominal_cp`).
- `src/plant.py`: Türbin fiziksel parametreleri (`TurbineParams`), aerodinamik tork (`aero_torque`), aktüatör doyumu/hız sınırı (`apply_actuator_limits`), 4. derece Runge–Kutta çözücü (`rk4_step`) ve 600-s free-run testi (`evaluate_dynamical_rollout`).
- `src/wind.py`: Basamak, rampa ve Ters FFT ile IEC 61400-1 Kaimal türbülanslı rüzgar üretimi (`generate_kaimal_wind`).
- `src/controllers.py`: Bode faz hesabı (`compute_esc_phase`), klasik `OTCController`, bizim `ESCController` (`command` ve `update_feedback` fonksiyonları) ve kapalı çevrim simülasyon döngüsü (`simulate_closed_loop`).
- `src/metrics.py`: Enerji [MWh], ideal MPPT kaybı [%], %1 bandına yakınsama süresi (`convergence_time`), tork toplam değişimi ve kısıt ihlali sayaçları.
- `src/animate.py`: Yan yana dönen iki 3 kanatlı türbinin (OTC vs. ESC) gerçek simülasyon açısıyla ($\theta(t) = \int \omega dt$) oluşturulan MP4 ve GIF animasyon kodu (`80x` zaman akışı, `1.0x` gerçek rotor dönüş hızı).
- `run_all.py`: Tek komutla (`python run_all.py`) tüm 72 simülasyonu, CSV'leri, 10 grafiği ve animasyonları sıfırdan sabit `seed` ile üreten ana dosya.

---

## 8. 15 Dakikalık Sunum İçin Zaman ve Rol Planı (2 Kişilik Grup)

> **Unutmayın:** Hoca sunum sırasında *"Şimdi diğer arkadaşın devam etsin"* veya *"Slayt 6'yı sen anlat"* diyebilir! Bu yüzden aşağıdaki bölümleme sadece normal akış içindir; **iki üye de tüm slaytları bilmelidir.**

1. **Slayt 1–3 (2 dk) — Giriş & Fiziksel Sistem:** Region II MPPT nedir, neden sabit OTC kanat aşınınca enerji kaybeder, tek kütleli NREL 5-MW denklemi ve aktüatör kısıtları.
2. **Slayt 4–5 (2.5 dk) — Veri Odaklı Regresyon & Free-Run Doğrulama:** 60/20/20 ayrımı, sadece Train'de normalizasyon, neden $d^*=6$ seçildi, 600-s free-run vs one-step farkı ($R^2 = 0.9996$).
3. **Slayt 6–7 (3 dk) — ESC Teorisi & Blok Diyagramı:** Kinetik enerji sızıntısı tuzağı ve eşleşmiş filtre çözümü, $-\%12$ iz hatasını yok eden logaritmik indeks + HPF, Bode faz formülü ve hız sensörü LPF'si.
4. **Slayt 8–14 (4.5 dk) — Simülasyon Sonuçları:** Kaimal PSD doğrulaması, Step/Ramp/Türbülans grafiklerinde $\hat{K}(t)$'nın hem aşağı hem yukarı doğru hedefe oturması, hız LPF'sinin tork hız ihlalini `%17.4 -> %0.0` yapması, $k \times a$ duyarlılık ısı haritası.
5. **Slayt 15 (1.5 dk) — Fiziksel Animasyon:** Gömülü GIF üzerinde ESC türbininin daha doğru devirde dönüp kümülatif enerjide öne geçişinin gösterimi (`80x` zaman, `1x` gerçek kanat dönüşü).
6. **Slayt 16–17 (1.5 dk) — Sonuç, Kısıtlar & Görev Dağılımı:** Başarılanlar, Region 2.5/3 pitch sınırı kısıtı, kararlılık uyarısı ve 2 kişilik görev tablosu.
