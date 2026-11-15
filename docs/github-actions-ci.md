# GitHub Actions CI — Adım Adım Rehber (AeroNav-RL)

Bu doküman, bu repoya CI (Continuous Integration) eklerken neyi neden yaptığımızı
anlatır. Önce kavramları, sonra senin yazdığın `ci.yml`'i satır satır, sonra da
uygulama adımlarını içerir.

---

## 1. CI nedir, neden istiyoruz?

**Continuous Integration**: her kod değişikliğinde, *senin makinenden bağımsız*,
temiz bir makinede testlerin otomatik çalışması.

Bu projede somut faydası:

| Problem | CI'nin çözümü |
|---|---|
| "Bende çalışıyordu" (`.venv`'inde kurulu ama `requirements.txt`'te olmayan paket) | Sıfırdan kurulum yapar, eksik bağımlılığı yakalar |
| `envs/` içinde bir refactor eski testi bozdu, fark etmedin | Push'ta kırmızı yanar |
| Recruiter GitHub'a bakıyor | README'de yeşil "CI passing" rozeti = profesyonellik sinyali |

Phase 2'de çok-ajanlı env + domain randomization eklerken tek-ajanlı env'i
bozmamak için CI özellikle değerli.

---

## 2. Temel kavramlar (5 tane, hepsi bu)

```
Event (olay)     →  Workflow (iş akışı)  →  Job (iş)  →  Step (adım)
   push               .github/workflows/     tests        - uses: ...
   pull_request       ci.yml                              - run: ...
```

- **Workflow**: Bir YAML dosyası. `.github/workflows/` klasöründe olmak *zorunda*.
- **Event**: Workflow'u tetikleyen şey (`push`, `pull_request`, `schedule`, manuel).
- **Job**: Kendi sanal makinesinde çalışan bir görev bloğu. Job'lar varsayılan
  olarak **paralel** çalışır ve birbirinin dosyalarını görmez.
- **Step**: Job içindeki tek bir komut. Sırayla çalışır. İki tipi var:
  - `run:` → kabuk komutu (bash)
  - `uses:` → başkasının yazdığı hazır **action**'ı çağırır (ör. `actions/checkout@v4`)
- **Runner**: Job'un koştuğu sanal makine. `ubuntu-latest` = GitHub'ın verdiği
  temiz Ubuntu VM'i. Public repolarda ücretsiz.

Zihinsel model: **Her job = sıfırdan kurulmuş boş bir Ubuntu laptop.** Python
kurulu değil, repo klonlanmamış, hiçbir şey yok. Her şeyi step'lerle sen kurarsın.

---

## 3. Senin `ci.yml`'in — satır satır

Dosya iyi yazılmış. Tek kritik sorunu var: **yanlış yerde** (bkz. Bölüm 5).
Aşağıda her bloğun ne işe yaradığı:

### 3.1 Tetikleyiciler

```yaml
on:
  push:
  pull_request:
  workflow_dispatch:
```

- `push:` → herhangi bir branch'e push yapıldığında çalışır.
- `pull_request:` → PR açıldığında/güncellendiğinde, *birleştirilmiş hali*
  üzerinde çalışır (merge sonrası neye benzeyeceğini test eder).
- `workflow_dispatch:` → Actions sekmesinde "Run workflow" butonu çıkar, elle
  tetiklersin. Debug için çok işe yarar.

> **Dikkat — çift koşum:** Bir branch'i push edip ondan PR açarsan aynı commit
> için iki koşum başlar (biri `push`, biri `pull_request`). Dakika israfı.
> Standart çözüm push'u sadece `main`'e sınırlamak:
> ```yaml
> on:
>   push:
>     branches: [main]
>   pull_request:
>   workflow_dispatch:
> ```

### 3.2 İzinler

```yaml
permissions:
  contents: read
```

Her koşuma otomatik bir `GITHUB_TOKEN` verilir. Varsayılan izinler geniş
olabilir; burada "sadece kodu okuyabil" diyoruz. **En az yetki prensibi** —
üçüncü parti bir action ele geçirilse bile repoya yazamaz. Güvenlik açısından
doğru refleks.

### 3.3 Eşzamanlılık

```yaml
concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true
```

Aynı branch'e arka arkaya 3 push yaparsan, eski 2 koşum iptal edilir; sadece en
son commit test edilir. `${{ ... }}` GitHub'ın ifade sözdizimi;
`github.workflow` ve `github.ref` hazır değişkenler (context).

### 3.4 Job tanımı

```yaml
jobs:
  tests:
    runs-on: ubuntu-latest
    timeout-minutes: 15
```

- `tests` → job'un kimliği (istediğin ismi verebilirsin).
- `runs-on` → runner tipi.
- `timeout-minutes: 15` → takılan bir job 6 saat boyunca dakika yakmasın diye
  emniyet freni. RL projesinde önemli: yanlışlıkla eklenen bir training komutu
  saatlerce dönebilir.

### 3.5 Ortam değişkenleri

```yaml
env:
  MPLBACKEND: Agg
  CUDA_VISIBLE_DEVICES: ""
  OMP_NUM_THREADS: "1"
  MKL_NUM_THREADS: "1"
```

Bu blok bu projeye **birebir doğru** ayarlanmış:

- `MPLBACKEND: Agg` → Runner'da ekran (display) yok. Matplotlib varsayılan
  backend'i açmaya çalışırsa çöker. `Agg` = başsız (headless) çizim.
  `make_plots.py` / `render_demo.py` import edilirse hayat kurtarır.
- `CUDA_VISIBLE_DEVICES: ""` → GPU yok zaten; torch'un GPU aramasını baştan
  kapatır, belirsiz davranışı engeller.
- `OMP_NUM_THREADS` / `MKL_NUM_THREADS: 1` → Runner 2 çekirdekli. PyTorch
  varsayılan olarak çok thread açıp *kendi kendine yavaşlar* (thread contention).
  Küçük CPU testlerinde tek thread daha hızlı ve daha deterministik.

### 3.6 Adımlar

```yaml
steps:
  - uses: actions/checkout@v4
```
Repoyu runner'a klonlar. **Bu olmadan hiçbir şey yok** — ilk step hep budur.
`@v4` = versiyon pini; action'ın gelecekteki kırıcı değişikliğinden korur.

```yaml
  - uses: actions/setup-python@v5
    with:
      python-version: "3.12"
      cache: pip
```
Python'ı kurar. `with:` = action'a verilen parametreler.
`cache: pip` → indirilen wheel'ları koşumlar arası saklar. Anahtarı
`requirements.txt`'in hash'inden üretir; dosya değişmedikçe cache'ten okur.
Torch gibi ~200MB'lık paketlerde ilk koşumdan sonra ciddi hız kazancı.

> Senin lokal Python'un 3.13. CI'da 3.12 seçmişsin — bu **bilinçli ve iyi** bir
> tercih: ML paketlerinin (torch, SB3) 3.12 için wheel desteği daha oturmuş
> durumda. İleride matrix ile ikisini birden test edebiliriz (Bölüm 7).

```yaml
  - name: Install CPU PyTorch
    run: python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```
**Rehberin en önemli püf noktası.** PyPI'daki varsayılan `torch` Linux'ta CUDA
kütüphanelerini de sürükler → ~2.5 GB indirme, dakikalarca kurulum, bazen disk
dolması. CPU-only index'ten kurunca ~200 MB. Runner'da GPU olmadığı için
kaybımız sıfır.

`name:` alanı zorunlu değil ama Actions arayüzünde adımın okunabilir başlığı
olur — kırmızı build'de hangi adımın patladığını anında görürsün.

```yaml
  - name: Install project dependencies
    run: python -m pip install -r requirements.txt
```
`requirements.txt` içinde `torch>=2.0.0` var; ama torch bir önceki adımda zaten
kurulduğu ve şartı sağladığı için pip onu **atlar** ve CUDA sürümünü çekmez.
Adım sırası tesadüf değil, kasıtlı.

```yaml
  - name: Check dependencies
    run: python -m pip check
```
Kurulu paketler arasında sürüm çakışması var mı? (ör. `supersuit` bir
`gymnasium` sürümü isterken `stable-baselines3` başka birini istiyorsa). Testler
geçse bile kırılgan bir ortamı erken yakalar.

```yaml
  - name: Run tests
    run: python -m pytest tests/ -q
```
`python -m pytest` (düz `pytest` değil) → çalışma dizinini `sys.path`'e ekler.
Bu repoda `tests/test_env.py` doğrudan `from envs.uav_navigation_env import ...`
yapıyor ve kök dizinde `conftest.py` yok; dolayısıyla `python -m` **şart**.
CLAUDE.md'de not düşülmüş olan davranışın tam karşılığı. `-q` = sade çıktı.

---

## 4. Ne test ediliyor?

```
tests/test_env.py                  → Gymnasium API uyumu, obs/action space
tests/test_curriculum.py           → engel sayısı curriculum'u
tests/test_algos.py                → PPO/SAC/RecurrentPPO registry
tests/test_domain_randomization.py → DR wrapper (Phase 2)
tests/test_pursuit_evasion.py      → PettingZoo Parallel API (Phase 2)
```

Hepsi saniyeler süren birim testler — eğitim (training) yok. **CI'da asla
training çalıştırma:** dakikaları yakar, flaky olur. CI'nin işi "kod bozuldu mu",
"agent iyi mi" değil.

---

## 5. Uygulama adımları

### Adım 1 — Dosyayı doğru yere taşı (kritik)

GitHub workflow dosyalarını **sadece** `.github/workflows/` altında arar. Kökteki
`ci.yml` sonsuza kadar sessizce yok sayılır.

```bash
mkdir -p .github/workflows
git mv ci.yml .github/workflows/ci.yml   # dosya henüz git'te değilse: mv
```

### Adım 2 — Push tetikleyicisini daralt

Bölüm 3.1'deki çift-koşum sorunu için `on.push.branches: [main]` ekle.

### Adım 3 — Lokalde doğrula

CI'ya güvenmeden önce aynı komutu kendi makinende çalıştır:

```bash
python -m pytest tests/ -q
```

Yeşilse push et. Kırmızıysa CI da kırmızı yanacak — önce burada düzelt.

### Adım 4 — Commit & push

```bash
git add .github/workflows/ci.yml
git commit -m "Add GitHub Actions CI for test suite"
git push
```

### Adım 5 — Sonucu izle

GitHub → repo → **Actions** sekmesi. Koşuma tıkla → `tests` job'ı → step'leri aç.
Her step'in logu ayrı ayrı açılır; hata hangi step'te kırmızıysa oradadır.

### Adım 6 — README rozeti

README'nin en üstüne:

```markdown
[![CI](https://github.com/Xreath/AeroNav-RL/actions/workflows/ci.yml/badge.svg)](https://github.com/Xreath/AeroNav-RL/actions/workflows/ci.yml)
```

Rozetin URL'i dosya adına bağlıdır (`ci.yml`) — dosyayı yeniden adlandırırsan
rozet kırılır.

---

## 6. Kırmızı build'i okuma refleksi

1. Actions → kırmızı koşuma tıkla.
2. Kırmızı ✗ olan **step**'i aç (adım isimleri bu yüzden önemli).
3. Logun **son 20 satırına** bak — gerçek hata orada, başında değil.
4. Hata tipine göre:

| Belirti | Muhtemel sebep |
|---|---|
| `ModuleNotFoundError: envs` | `pytest` `python -m` olmadan çağrılmış (cwd `sys.path`'te değil) |
| `ModuleNotFoundError: <paket>` | Paket `.venv`'inde var ama `requirements.txt`'te yok |
| `Could not find a version that satisfies...` | Seçilen Python sürümü için wheel yok → `python-version`'ı değiştir |
| Matplotlib / display hatası | `MPLBACKEND: Agg` eksik |
| Job 15 dk'da kesildi | Yanlışlıkla ağır bir iş (training) çalışıyor |

5. Düzelt → commit → push. Her push yeni bir koşum başlatır. `workflow_dispatch`
   sayesinde kod değiştirmeden elle de tekrar tetikleyebilirsin.

---

## 7. Sonraki seviye (şimdi değil, işleyince)

**Matrix** — aynı job'ı birden fazla konfigürasyonla koşturur:

```yaml
    strategy:
      fail-fast: false
      matrix:
        python-version: ["3.10", "3.12"]
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
```
`fail-fast: false` → biri patlayınca diğerleri iptal olmasın; hangi sürümlerde
kırıldığını topluca görürsün. README'de "Python 3.10+" yazdığın için en alt ve en
üst sürümü test etmek dürüstlük meselesi.

**Lint job'ı** — testlerden bağımsız, paralel çalışan ikinci bir job:

```yaml
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pipx run ruff check .
```

**Diğer fikirler:**
- `pytest --cov` ile kapsam (coverage) raporu.
- `actions/upload-artifact` ile üretilen plot/GIF'leri koşuma iliştirme.
- `schedule:` ile haftalık koşum — bağımlılık güncellemelerinin kırdığı şeyleri yakalar.

---

## 8. Sık yapılan hatalar

1. **Dosyayı `.github/workflows/` dışına koymak** → hiçbir şey olmaz, hata da
   vermez. En sinir bozucu hata bu.
2. **YAML girintisi** — sekme (tab) yasak, sadece boşluk. `steps:` altındaki her
   öğe `- ` ile başlar.
3. **Action versiyonunu pinlememek** (`@v4` yerine `@main`) → bir sabah CI'nin
   sebepsiz kırılır.
4. **Sırrı (secret) YAML'a yazmak** → repo public, herkes görür. Secret'lar
   GitHub → Settings → Secrets'ta durur, `${{ secrets.NAME }}` ile okunur.
5. **CI'da model eğitmek** → dakikaların biter, koşum flaky olur.
6. **Model dosyası (`.zip`) commit etmek** → repo şişer; `.gitignore`'da kalsın.

---

## 9. Kendi kendine test soruları

1. `actions/checkout@v4` adımını silsen ilk hata ne olurdu?
2. `python -m pytest` yerine `pytest` yazsaydık hangi test patlardı, neden?
3. `Install CPU PyTorch` adımını `requirements.txt` kurulumundan *sonraya*
   taşısak ne değişirdi?
4. `concurrency` bloğunu silersen ne olur?
5. Rozet neden `ci.yml` dosya adına bağlı?

*(Cevaplar: 1 → repo klonlanmadığı için `requirements.txt` bulunamaz. 2 → kök
dizin `sys.path`'e girmez, `import envs` başarısız olur. 3 → pip önce PyPI'dan
CUDA'lı torch'u indirir, ~2.5 GB ve dakikalarca bekleme. 4 → arka arkaya
push'larda eski koşumlar iptal edilmez, hepsi paralel döner. 5 → rozet URL'i
`actions/workflows/<dosya-adı>/badge.svg` biçimindedir.)*
