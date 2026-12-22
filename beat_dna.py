#!/usr/bin/env python3
"""
Colab-скрипт BEAT DNA: полный разбор трека → всё, что нужно, чтобы сделать похожий бит.

Что узнаёт:
  • BPM (+ half/double-time), размер, сетку долей и тактов, стабильность темпа
  • тональность (голосование 3 профилей + аккорды + MIDI + Essentia), строй A4, Camelot, лад/гамму
  • аккорды по тактам, главный луп прогрессии, римские ступени, ноты аккордов
  • структуру (интро/куплет/хук/брейк/аутро) по тактам и что звучит в каждой секции
  • барабаны по отдельности (кик, снейр/клэп, хэты, томы, райд, крэш): паттерн-сетку,
    свинг, хэт-роллы (1/32, триоли), гуманизацию, velocity, half-time, характер звуков
  • 808/бас: ноты, глайды, длину, дисторшн, совпадение с киком, сайдчейн
  • мелодию: инструмент, диапазон, длину лупа, плотность, частые ноты
  • сведение/мастер: LUFS, true peak, динамику, стерео по полосам, баланс частот, EQ-кривую
  • жанр/настроение/инструменты (CLAP + Essentia Discogs-400)

Что отдаёт (ZIP по ссылке на 7 дней):
  REPORT_RU.txt (читаемый «рецепт бита»), analysis.json (все цифры),
  MIDI (полный, по стемам, на сетке BPM, аккорды, барабаны, главный драм-луп, ALL_IN_ONE),
  стемы (вокал/бас/барабаны/гитара/пиано/остальное + кик/снейр/хэты/томы/райд/крэш),
  one-shot сэмплы (кик, снейр, хэт, 808 ...), лупы, графики PNG.

Модели: BS-Roformer-SW (6 стемов), MDX23C DrumSep, Beat This! (ISMIR 2024), lv-chordia,
dettato (audio→MIDI), LAION CLAP music, Essentia Discogs-EffNet.

Как использовать:
  1. Открой https://colab.research.google.com
  2. Runtime → Change runtime type → T4 GPU
  3. !curl -sL <ссылка на этот файл> > beat_dna.py && python3 -u beat_dna.py
  4. Вставь прямую ссылку на трек (mp3/wav/flac/m4a/ogg или ZIP)
"""
import os, sys
from urllib.parse import urlparse

print("Сначала укажи прямую ссылку на трек.", flush=True)
TRACK_URL = sys.argv[1].strip() if len(sys.argv) > 1 else input(
    "Вставь прямую ссылку на скачивание трека (mp3/wav/flac/m4a/ogg или ZIP): "
).strip()
parsed_url = urlparse(TRACK_URL)
if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
    sys.exit("❌ Нужна полноценная ссылка, начинающаяся с http:// или https://")

import subprocess, glob, zipfile, re, shutil, shlex, json, time, math, traceback, warnings, gc
from urllib.request import Request, urlopen
from collections import Counter

# ============ НАСТРОЙКИ ============
TEMPSHARE_DURATION = 7          # срок действия ссылки, дней
SR = 44100
CLAP_MODEL = "laion/larger_clap_music"
STEM_MODEL = "BS-Roformer-SW.ckpt"          # 6 стемов: vocals, bass, drums, guitar, piano, other
STEM_FALLBACK = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DRUMSEP_MODEL = "MDX23C-DrumSep-aufr33-jarredou.ckpt"  # kick, snare, toms, hh, ride, crash
WORK, OUT = "beat_dna_work", "beat_dna_out"
AUDIO_EXT = (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".opus", ".aiff", ".aif", ".wma")
TOTAL_STEPS = 17
# ==================================

ERRORS = []
_step = [0]


def run(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode != 0:
        sys.exit(f"❌ Команда завершилась с ошибкой: {cmd}")
    return r


def step(title):
    _step[0] += 1
    print(f"\n[{_step[0]}/{TOTAL_STEPS}] {title}", flush=True)


class Guard:
    """Шаг, который не должен ронять весь разбор: ошибка → предупреждение и дальше."""

    def __init__(self, name):
        self.name = name
        self.ok = False

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            self.ok = True
            return False
        if et in (KeyboardInterrupt, SystemExit):
            return False
        msg = f"{self.name}: {ev!r}"[:400]
        print(f"   ⚠️ {msg} — продолжаю без этого шага", flush=True)
        tb_lines = traceback.format_exception(et, ev, tb)[-3:]
        print("".join("      " + x for x in "".join(tb_lines).splitlines(True)), flush=True)
        ERRORS.append(msg)
        return True


print("=" * 64)
print("  BEAT DNA — полный разбор трека для создания похожего бита")
print("=" * 64)

# ---------------------------------------------------------------- 1. установка
step("Установка пакетов (2-4 мин)...")
run('pip install -q "audio-separator[gpu]" dettato beat-this pyloudnorm pretty_midi audioread soxr einops '
    '"rotary-embedding-torch>=0.6.1,<0.7"')
run('pip install -q --no-deps "lv-chordia @ git+https://github.com/openmirlab/lv-chordia.git"', check=False)
run("pip install -q essentia-tensorflow", check=False)
if shutil.which("ffmpeg") is None:
    run("apt-get -qq update && apt-get -qq install -y ffmpeg > /dev/null")
else:
    print("   ✓ ffmpeg уже установлен")

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import soundfile as sf
import soxr
import scipy.signal as sps
import torch
import librosa
import pretty_midi

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    print("   ⚠️ GPU не найден — будет ОЧЕНЬ медленно. Runtime → Change runtime type → T4 GPU")

for d in (WORK, OUT):
    shutil.rmtree(d, ignore_errors=True)
for d in (f"{WORK}/stems", f"{WORK}/sep", f"{WORK}/models", f"{OUT}/midi", f"{OUT}/stems", f"{OUT}/samples",
          f"{OUT}/loops", f"{OUT}/plots"):
    os.makedirs(d, exist_ok=True)


def free_gpu():
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- 2. скачивание
step("Скачивание трека...")
try:
    request = Request(TRACK_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=180) as response, open(f"{WORK}/input_track", "wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
except Exception as error:
    sys.exit(f"❌ Не удалось скачать трек: {error}")
if os.path.getsize(f"{WORK}/input_track") <= 1000:
    sys.exit("❌ Трек не скачался или файл слишком маленький (проверь, что ссылка прямая)")
print(f"   ✓ Скачано: {os.path.getsize(f'{WORK}/input_track') // 1024} KB")

source_path = f"{WORK}/input_track"
TRACK_NAME = os.path.splitext(os.path.basename(parsed_url.path))[0] or "track"
if zipfile.is_zipfile(source_path):
    with zipfile.ZipFile(source_path) as z:
        z.extractall(f"{WORK}/zip")
    found = sorted(m for m in glob.glob(f"{WORK}/zip/**/*", recursive=True)
                   if os.path.isfile(m) and m.lower().endswith(AUDIO_EXT) and "__MACOSX" not in m
                   and not os.path.basename(m).startswith("._"))
    if not found:
        sys.exit("❌ В архиве нет аудиофайлов")
    if len(found) > 1:
        print(f"   ⚠️ В архиве {len(found)} треков — разбираю первый: {os.path.basename(found[0])}")
    source_path = found[0]
    TRACK_NAME = os.path.splitext(os.path.basename(found[0]))[0]
TRACK_NAME = re.sub(r"[^A-Za-z0-9А-Яа-я._-]+", "_", TRACK_NAME).strip("._") or "track"

# ---------------------------------------------------------------- 3. конвертация
step("Конвертация в WAV 44.1 кГц стерео...")
MIX = f"{WORK}/mix.wav"
r = run(f"ffmpeg -y -i {shlex.quote(source_path)} -vn -ar {SR} -ac 2 -c:a pcm_s16le {shlex.quote(MIX)} -loglevel error",
        check=False)
if r.returncode != 0 or not os.path.exists(MIX):
    sys.exit("❌ Не удалось сконвертировать трек")


def load(path, sr=None, mono=True):
    y, s = sf.read(path, dtype="float32", always_2d=True)
    if sr and s != sr:
        y = soxr.resample(y, s, sr).astype(np.float32)
        s = sr
    y = y.T
    return (y.mean(0) if mono else y), s


def dbv(x):
    return 20 * np.log10(np.maximum(np.asarray(x, dtype=np.float64), 1e-10))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


MIX_ST, _ = load(MIX, mono=False)
MIX_MONO = MIX_ST.mean(0)
DUR = len(MIX_MONO) / SR
print(f"   ✓ {TRACK_NAME}: {DUR:.1f} с")
REPORT = {"track": TRACK_NAME, "duration_s": round(DUR, 2), "source_url": TRACK_URL}

NOTES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
NAMES = NOTES_SHARP


def nn(pc):
    return NAMES[int(pc) % 12]


def midi_name(m):
    m = int(round(m))
    return f"{nn(m % 12)}{m // 12 - 1}"


# ---------------------------------------------------------------- 4. стемы
step(f"Разделение на 6 стемов ({STEM_MODEL})...")
STEMS = {}
DRUM_STEMS = {}


def separate(model_name, src, outdir):
    from audio_separator.separator import Separator
    shutil.rmtree(outdir, ignore_errors=True)
    os.makedirs(outdir, exist_ok=True)
    sep = Separator(output_dir=outdir, output_format="WAV", model_file_dir=os.path.abspath(f"{WORK}/models"))
    sep.load_model(model_filename=model_name)
    sep.separate(src)
    res = {}
    for p in glob.glob(os.path.join(outdir, "*.wav")):
        m = re.search(r"_\(([^)]+)\)_", os.path.basename(p))
        if m:
            res[m.group(1).strip().lower()] = p
    del sep
    free_gpu()
    return res


t0 = time.time()
for model_name in (STEM_MODEL, STEM_FALLBACK):
    with Guard(f"разделение {model_name}"):
        got = separate(model_name, MIX, f"{WORK}/sep/main")
        alias = {"vocal": "vocals", "drum": "drums", "instrumental": None, "no vocals": None}
        for k, p in got.items():
            k2 = alias.get(k, k)
            if k2:
                dst = f"{WORK}/stems/{k2}.wav"
                shutil.move(p, dst)
                STEMS[k2] = dst
        if "drums" in STEMS and "bass" in STEMS:
            print(f"   ✓ {model_name}: {', '.join(sorted(STEMS))} за {time.time() - t0:.0f} с")
            break
        STEMS.clear()
if not STEMS:
    print("   ⚠️ Стемы не получились — дальше анализ идёт по общему миксу")

step(f"Разделение барабанов на кик/снейр/хэты/томы/райд/крэш ({DRUMSEP_MODEL})...")
if "drums" in STEMS:
    with Guard("DrumSep"):
        got = separate(DRUMSEP_MODEL, STEMS["drums"], f"{WORK}/sep/drums")
        alias = {"hihat": "hh", "hi-hat": "hh", "tom": "toms", "cymbals": "crash"}
        for k, p in got.items():
            k2 = alias.get(k, k)
            dst = f"{WORK}/stems/drums_{k2}.wav"
            shutil.move(p, dst)
            DRUM_STEMS[k2] = dst
        print(f"   ✓ {', '.join(sorted(DRUM_STEMS))}")
else:
    print("   — пропущено (нет стема барабанов)")

STEM_AUDIO = {}       # имя → моно 22050 Гц (для анализа)
STEM_LEVEL = {}       # имя → RMS dBFS
for name, p in list(STEMS.items()) + [(f"drums_{k}", v) for k, v in DRUM_STEMS.items()]:
    with Guard(f"чтение стема {name}"):
        y, _ = load(p, sr=22050)
        STEM_AUDIO[name] = y
        STEM_LEVEL[name] = round(float(dbv(rms(y) + 1e-12)), 1)
ACTIVE = {k for k, v in STEM_LEVEL.items() if v > -50}
REPORT["stems_rms_dbfs"] = STEM_LEVEL

HARM_PARTS = [s for s in ("bass", "other", "piano", "guitar") if s in ACTIVE]
INSTR_PATH = f"{WORK}/instrumental_no_vocals.wav"
HARM_PATH = f"{WORK}/harmonic_no_drums_no_vocals.wav"
if STEMS:
    with Guard("сборка инструментала"):
        acc_i, acc_h = None, None
        for s in ("bass", "drums", "other", "piano", "guitar"):
            if s in STEMS:
                y, _ = load(STEMS[s], mono=False)
                acc_i = y if acc_i is None else acc_i[:, :y.shape[1]] + y[:, :acc_i.shape[1]]
                if s != "drums":
                    acc_h = y if acc_h is None else acc_h[:, :y.shape[1]] + y[:, :acc_h.shape[1]]
        sf.write(INSTR_PATH, acc_i.T, SR)
        sf.write(HARM_PATH, acc_h.T, SR)
if not os.path.exists(INSTR_PATH):
    shutil.copy(MIX, INSTR_PATH)
if not os.path.exists(HARM_PATH):
    y_h = librosa.effects.harmonic(MIX_MONO)
    sf.write(HARM_PATH, y_h, SR)

# ---------------------------------------------------------------- 5. темп и сетка
step("Темп, доли, такты (Beat This! — SOTA ISMIR 2024)...")
beats, downbeats = np.array([]), np.array([])
with Guard("Beat This!"):
    from beat_this.inference import File2Beats
    f2b = File2Beats(checkpoint_path="final0", device=device, dbn=False)
    beats, downbeats = f2b(MIX)
    beats, downbeats = np.asarray(beats, float), np.asarray(downbeats, float)
    del f2b
    free_gpu()
if len(beats) < 8:
    with Guard("librosa beat_track"):
        _, bt = librosa.beat.beat_track(y=librosa.resample(MIX_MONO, orig_sr=SR, target_sr=22050), sr=22050, units="time")
        beats = np.asarray(bt, float)
        downbeats = beats[::4]
if len(beats) < 8:
    beats = np.arange(0, DUR, 0.5)
    downbeats = beats[::4]


class Grid:
    def __init__(self, beats, downbeats, duration):
        beats = np.unique(np.round(np.asarray(beats, float), 4))
        ibi = float(np.median(np.diff(beats)))
        self.ibi = ibi
        bpb, first = 4, 0
        if len(downbeats) >= 2:
            idx = [int(np.argmin(np.abs(beats - d))) for d in downbeats]
            counts = [b - a for a, b in zip(idx, idx[1:]) if 2 <= b - a <= 7]
            if counts:
                bpb = Counter(counts).most_common(1)[0][0]
            first = idx[0]
        elif len(downbeats) == 1:
            first = int(np.argmin(np.abs(beats - downbeats[0])))
        n_pre = int(math.ceil(max(beats[0], 0) / ibi)) + bpb + 1
        pre = beats[0] - ibi * np.arange(n_pre, 0, -1)
        n_post = int(math.ceil(max(0.0, duration - beats[-1]) / ibi)) + bpb + 2
        post = beats[-1] + ibi * np.arange(1, n_post + 1)
        self.t = np.concatenate([pre, beats, post])
        self.idx = np.arange(len(self.t), dtype=float)
        db = first + n_pre
        while self.t[db] > 1e-6 and db - bpb >= 0:
            db -= bpb
        self.db0, self.bpb = db, bpb
        self.nbars = int(math.ceil(self.bar_pos(duration) - 1e-6))

    def beat_pos(self, t):
        return np.interp(t, self.t, self.idx) - self.db0

    def bar_pos(self, t):
        return self.beat_pos(t) / self.bpb

    def time_of_beat(self, b):
        return np.interp(np.asarray(b, float) + self.db0, self.idx, self.t)

    def bar_start(self, k):
        return float(self.time_of_beat(k * self.bpb))

    def bar_of(self, t):
        return int(math.floor(float(self.bar_pos(t)) + 1e-6))


GRID = Grid(beats, downbeats, DUR)
BPB = GRID.bpb
ibis = np.diff(beats)
BPM_RAW = 60.0 / float(np.median(ibis))
BPM = round(BPM_RAW) if abs(BPM_RAW - round(BPM_RAW)) < 0.2 else round(BPM_RAW, 1)
bar_bpm = []
for k in range(GRID.nbars):
    a, b = GRID.bar_start(k), GRID.bar_start(k + 1)
    bar_bpm.append(round(60 * BPB / (b - a), 1) if b > a else BPM)
tempo_std = float(np.std(60.0 / ibis[(ibis > 0.2) & (ibis < 2)])) if len(ibis) > 3 else 0.0
alt_bpm = None
if BPM < 90:
    alt_bpm = round(BPM * 2, 1)
elif BPM > 150:
    alt_bpm = round(BPM / 2, 1)
BAR_TIMES = [round(GRID.bar_start(k), 3) for k in range(GRID.nbars + 1)]
REPORT["tempo"] = {"bpm": BPM, "bpm_precise": round(BPM_RAW, 2), "alt_half_double_bpm": alt_bpm,
                   "time_signature": f"{BPB}/4", "tempo_std_bpm": round(tempo_std, 2),
                   "tempo_stable": tempo_std < 2.0, "bars": GRID.nbars,
                   "first_downbeat_s": round(float(downbeats[0]), 3) if len(downbeats) else None,
                   "beats_s": [round(float(b), 3) for b in beats], "downbeats_s": [round(float(b), 3) for b in downbeats],
                   "bar_start_times_s": BAR_TIMES, "bpm_per_bar": bar_bpm}
print(f"   ✓ BPM {BPM} ({BPM_RAW:.2f}), размер {BPB}/4, тактов {GRID.nbars}, разброс темпа ±{tempo_std:.1f}")

# ---------------------------------------------------------------- 6. MIDI (dettato)
step("Перевод в MIDI: микс и каждый стем (dettato)...")
TR = {}
with Guard("dettato"):
    from dettato import Dettato
    dmodel = Dettato.from_pretrained(device)
    DETTATO_SKIP = ("vocals", "drums")   # FAST: вокал не нужен для recreate бита, барабаны берутся из DrumSep-onset'ов
    sources = [("mix", MIX)] + [(s, STEMS[s]) for s in ("bass", "other", "piano", "guitar")
                                if s in STEMS and s in ACTIVE and s not in DETTATO_SKIP]
    DETTATO_LIMIT_SEC = 120              # FAST: транскрибируем первые 2 минуты каждого источника
    for name, path in sources:
        with Guard(f"dettato {name}"):
            t1 = time.time()
            src_path = path
            try:
                data, sr_lim = sf.read(path, always_2d=True)
                cut = int(DETTATO_LIMIT_SEC * sr_lim)
                if data.shape[0] > cut:
                    src_path = f"{WORK}/trim_{name}.wav"
                    sf.write(src_path, data[:cut], sr_lim)
            except Exception:
                src_path = path
            res = dmodel.transcribe(src_path)
            tracks = []
            for t in res.tracks:
                if name == "drums" and not t.is_drum:
                    continue
                if name not in ("mix", "drums") and t.is_drum:
                    continue
                if len(t.notes):
                    tracks.append({"name": t.name, "program": int(t.program), "is_drum": bool(t.is_drum),
                                   "notes": np.asarray(t.notes, float)})
            TR[name] = {"tracks": tracks, "tuning_cents": res.info.get("tuning_cents")}
            print(f"   ✓ {name}: {len(tracks)} дорожек, {sum(len(t['notes']) for t in tracks)} нот за {time.time() - t1:.0f} с "
                  f"[{', '.join(t['name'] for t in tracks)}]")
            free_gpu()
    del dmodel
    free_gpu()


def pitched_notes(name, max_pitch=127):
    arr = [t["notes"] for t in TR.get(name, {}).get("tracks", []) if not t["is_drum"]]
    if not arr:
        return np.zeros((0, 4))
    n = np.concatenate(arr)
    n = n[n[:, 2] <= max_pitch]
    return n[np.argsort(n[:, 0])]


# ---------------------------------------------------------------- 7. аккорды
step("Аккорды (lv-chordia, словарь ~170 аккордов)...")
CHORDS = []    # (start, end, label)
with Guard("lv-chordia"):
    from lv_chordia import chord_recognition
    raw = chord_recognition(os.path.abspath(INSTR_PATH), chord_dict_name="submission")  # lv-chordia резолвит относительный путь от своей папки
    for c in raw:
        CHORDS.append((float(c["start_time"]), float(c["end_time"]), str(c["chord"])))
    free_gpu()
if not CHORDS:
    with Guard("аккорды (резервный метод)"):
        yh, srh = load(HARM_PATH, sr=22050)
        hop = 2048
        ch = librosa.feature.chroma_cqt(y=yh, sr=srh, hop_length=hop)
        ft = librosa.frames_to_time(np.arange(ch.shape[1]), sr=srh, hop_length=hop)
        en = librosa.feature.rms(y=yh, frame_length=hop * 2, hop_length=hop)[0][:ch.shape[1]]
        tmpl, labs = [], []
        for pc in range(12):
            for q, iv in (("maj", (0, 4, 7)), ("min", (0, 3, 7))):
                v = np.zeros(12)
                v[[(pc + i) % 12 for i in iv]] = 1
                tmpl.append(v / np.linalg.norm(v))
                labs.append(f"{NOTES_SHARP[pc]}:{q}")
        tmpl = np.array(tmpl)
        thr = np.percentile(en, 20)
        for k in range(GRID.nbars * 2):
            a = float(GRID.time_of_beat(k * BPB / 2))
            b = float(GRID.time_of_beat((k + 1) * BPB / 2))
            m = (ft >= a) & (ft < b)
            if not m.any():
                continue
            v = ch[:, m].mean(1)
            lab = "N" if en[m].mean() < thr else labs[int(np.argmax(tmpl @ (v / (np.linalg.norm(v) + 1e-9))))]
            if CHORDS and CHORDS[-1][2] == lab:
                CHORDS[-1] = (CHORDS[-1][0], b, lab)
            else:
                CHORDS.append((a, b, lab))
print(f"   ✓ найдено смен аккордов: {len(CHORDS)}")

ROOTS = {"C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4, "E#": 5, "F": 5, "F#": 6,
         "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11}
QUAL = {"maj": [0, 4, 7], "min": [0, 3, 7], "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "min7": [0, 3, 7, 10],
        "dim": [0, 3, 6], "aug": [0, 4, 8], "sus2": [0, 2, 7], "sus4": [0, 5, 7], "sus4(b7)": [0, 5, 7, 10],
        "min6": [0, 3, 7, 9], "maj6": [0, 4, 7, 9], "9": [0, 4, 7, 10, 14], "maj9": [0, 4, 7, 11, 14],
        "min9": [0, 3, 7, 10, 14], "hdim7": [0, 3, 6, 10], "dim7": [0, 3, 6, 9], "minmaj7": [0, 3, 7, 11],
        "11": [0, 4, 7, 10, 14, 17], "min11": [0, 3, 7, 10, 14, 17], "13": [0, 4, 7, 10, 14, 21], "5": [0, 7],
        "1": [0]}
SUFFIX = {"maj": "", "min": "m", "7": "7", "maj7": "maj7", "min7": "m7", "dim": "dim", "aug": "aug", "sus2": "sus2",
          "sus4": "sus4", "min6": "m6", "maj6": "6", "9": "9", "maj9": "maj9", "min9": "m9", "hdim7": "m7b5",
          "dim7": "dim7", "minmaj7": "mMaj7", "11": "11", "min11": "m11", "13": "13", "5": "5", "1": "(unison)"}


def degree_semitones(d):
    d = str(d).strip()
    acc = d.count("#") - d.count("b")
    digits = re.sub(r"[^0-9]", "", d)
    if not digits:
        return 0
    n = int(digits)
    return [0, 2, 4, 5, 7, 9, 11][(n - 1) % 7] + 12 * ((n - 1) // 7) + acc


def parse_chord(lab):
    if not lab or lab in ("N", "X"):
        return None
    m = re.match(r"^([A-G][#b]?)(?::([^/(]*))?(\(([^)]*)\))?(?:/(.+))?$", lab.strip())
    if not m or m.group(1) not in ROOTS:
        return None
    root = ROOTS[m.group(1)]
    q = (m.group(2) or "maj").strip() or "maj"
    ivs = list(QUAL.get(q, QUAL["min"] if q.startswith("min") else QUAL["maj"]))
    if m.group(4):
        for e in m.group(4).split(","):
            e = e.strip()
            if not e:
                continue
            if e.startswith("*"):
                s = degree_semitones(e[1:])
                ivs = [i for i in ivs if i % 12 != s % 12]
            else:
                ivs.append(degree_semitones(e))
    bass = (root + degree_semitones(m.group(5))) % 12 if m.group(5) else root
    return {"root": root, "quality": q, "intervals": sorted(set(ivs)), "bass": bass}


def chord_name(lab):
    c = parse_chord(lab)
    if not c:
        return "N.C."
    s = nn(c["root"]) + SUFFIX.get(c["quality"], c["quality"])
    if c["bass"] != c["root"]:
        s += "/" + nn(c["bass"])
    return s


# ---------------------------------------------------------------- 8. тональность
step("Тональность, строй, лад (3 профиля + аккорды + MIDI + Essentia)...")
PROFILES = {
    "krumhansl": ([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
                  [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
    "temperley": ([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0],
                  [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0]),
    "albrecht": ([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081],
                 [0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052]),
}


def key_scores(vec):
    vec = np.asarray(vec, float)
    if vec.sum() <= 0 or np.std(vec) == 0:
        return np.zeros(24)
    sc = np.zeros(24)
    for maj, mnr in PROFILES.values():
        for pc in range(12):
            sc[pc] += np.corrcoef(np.roll(maj, pc), vec)[0, 1]
            sc[12 + pc] += np.corrcoef(np.roll(mnr, pc), vec)[0, 1]
    return sc / len(PROFILES)


def key_label(i):
    pc, minor = i % 12, i >= 12
    flat = pc in ({2, 7, 0, 5, 10, 3} if minor else {5, 10, 3, 8, 1, 6})
    return (NOTES_FLAT if flat else NOTES_SHARP)[pc] + ("m" if minor else "")


def camelot(pc, minor):
    n = ((8 + 7 * (pc - 9)) % 12 if minor else (8 + 7 * pc) % 12) or 12
    return f"{n}{'A' if minor else 'B'}"


KEY = None
TUNING_CENTS = 0.0
PC_HIST = np.ones(12)
with Guard("тональность"):
    yh, srh = load(HARM_PATH, sr=22050)
    tun = float(librosa.estimate_tuning(y=yh, sr=srh))
    TUNING_CENTS = round(tun * 100, 1)
    chroma = librosa.feature.chroma_cqt(y=yh, sr=srh, hop_length=2048, bins_per_octave=36, tuning=tun)
    w = librosa.feature.rms(y=yh, frame_length=4096, hop_length=2048)[0][:chroma.shape[1]]
    chroma_vec = (chroma[:, :len(w)] * w).sum(1)
    chroma_vec = chroma_vec / (chroma_vec.sum() + 1e-9)
    if "bass" in STEM_AUDIO:
        cb = librosa.feature.chroma_cqt(y=STEM_AUDIO["bass"], sr=22050, hop_length=2048, fmin=librosa.note_to_hz("C1"),
                                        n_octaves=4, tuning=tun)
        wb = librosa.feature.rms(y=STEM_AUDIO["bass"], frame_length=4096, hop_length=2048)[0][:cb.shape[1]]
        bvec = (cb[:, :len(wb)] * wb).sum(1)
        chroma_vec = chroma_vec + 0.5 * bvec / (bvec.sum() + 1e-9)
    s_chroma = key_scores(chroma_vec)
    chord_vec = np.zeros(12)
    for a, b, lab in CHORDS:
        c = parse_chord(lab)
        if c:
            for iv in c["intervals"]:
                chord_vec[(c["root"] + iv) % 12] += (b - a)
            chord_vec[c["root"]] += (b - a)
            chord_vec[c["bass"]] += 0.5 * (b - a)
    s_chord = key_scores(chord_vec)
    midi_vec = np.zeros(12)
    for s in ("bass", "other", "piano", "guitar", "vocals"):
        n = pitched_notes(s)
        for on, off, p, v in n:
            midi_vec[int(p) % 12] += (off - on) * (2.0 if s == "bass" else 1.0)
    if midi_vec.sum() == 0:
        for on, off, p, v in pitched_notes("mix"):
            midi_vec[int(p) % 12] += (off - on)
    s_midi = key_scores(midi_vec)
    total = 0.45 * s_chroma + 0.35 * s_chord + 0.20 * s_midi
    PC_HIST = chroma_vec / chroma_vec.sum() + (midi_vec / midi_vec.sum() if midi_vec.sum() else 0)
    order = np.argsort(-total)
    best, second = int(order[0]), int(order[1])
    KEY = {"index": best, "tonic": best % 12, "minor": best >= 12, "name": key_label(best),
           "confidence": round(float((total[best] - total[second]) / (abs(total[best]) + 1e-9)), 3),
           "alternatives": [[key_label(int(i)), round(float(total[i]), 3)] for i in order[1:4]],
           "votes": {"chroma": key_label(int(np.argmax(s_chroma))), "chords": key_label(int(np.argmax(s_chord))),
                     "midi": key_label(int(np.argmax(s_midi)))}}
    if (KEY["minor"] and KEY["tonic"] in {2, 7, 0, 5, 10, 3}) or (not KEY["minor"] and KEY["tonic"] in {5, 10, 3, 8, 1, 6}):
        NAMES = NOTES_FLAT
if KEY:
    tonic, minor = KEY["tonic"], KEY["minor"]
    rel_pc = (tonic + 3) % 12 if minor else (tonic - 3) % 12
    KEY["relative"] = key_label(rel_pc + (0 if minor else 12))
    KEY["camelot"] = camelot(tonic, minor)
    KEY["full_name"] = f"{nn(tonic)} {'minor' if minor else 'major'}"
    scale = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    KEY["scale_notes"] = [nn(tonic + i) for i in scale]
    MODES = {"натуральный минор (aeolian)": [0, 2, 3, 5, 7, 8, 10], "гармонический минор": [0, 2, 3, 5, 7, 8, 11],
             "фригийский (phrygian)": [0, 1, 3, 5, 7, 8, 10], "дорийский (dorian)": [0, 2, 3, 5, 7, 9, 10],
             "фригийский доминантовый": [0, 1, 4, 5, 7, 8, 10], "мелодический минор": [0, 2, 3, 5, 7, 9, 11],
             "минорная пентатоника": [0, 3, 5, 7, 10], "блюзовая": [0, 3, 5, 6, 7, 10], "локрийский": [0, 1, 3, 5, 6, 8, 10]} \
        if minor else \
        {"мажор (ionian)": [0, 2, 4, 5, 7, 9, 11], "миксолидийский": [0, 2, 4, 5, 7, 9, 10],
         "лидийский": [0, 2, 4, 6, 7, 9, 11], "мажорная пентатоника": [0, 2, 4, 7, 9], "гармонический мажор": [0, 2, 4, 5, 7, 8, 11]}
    h = np.roll(PC_HIST / PC_HIST.sum(), -tonic)
    mode_scores = []
    for mname, sc in MODES.items():
        inside = h[sc].sum()
        mode_scores.append((mname, round(float(inside - 0.15 * len(sc) / 7), 3), [nn(tonic + i) for i in sc]))
    mode_scores.sort(key=lambda x: -x[1])
    KEY["mode_candidates"] = [{"mode": m, "score": s, "notes": n} for m, s, n in mode_scores[:3]]
    KEY["pitch_class_usage_pct"] = {nn(i): round(float(PC_HIST[i] / PC_HIST.sum() * 100), 1) for i in range(12)}
DET_TUNING = next((v["tuning_cents"] for v in TR.values() if v.get("tuning_cents") is not None), None)
REPORT["key"] = KEY
REPORT["tuning"] = {"cents_from_A440": TUNING_CENTS, "a4_hz": round(440 * 2 ** (TUNING_CENTS / 1200), 2),
                    "dettato_tuning_cents": DET_TUNING}
if KEY:
    print(f"   ✓ {KEY['name']} ({KEY['full_name']}), Camelot {KEY['camelot']}, уверенность {KEY['confidence']}, "
          f"строй A4={REPORT['tuning']['a4_hz']} Гц")

ROMAN = {0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV", 6: "#IV", 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII"}


def roman(lab):
    c = parse_chord(lab)
    if not c or not KEY:
        return "-"
    r = ROMAN[(c["root"] - KEY["tonic"]) % 12]
    q = c["quality"]
    if q.startswith("min") or q in ("hdim7", "dim", "dim7"):
        r = r.lower()
    if q in ("dim", "dim7"):
        r += "°"
    elif q == "hdim7":
        r += "ø"
    elif q == "aug":
        r += "+"
    suf = {"7": "7", "maj7": "maj7", "min7": "7", "9": "9", "min9": "9", "maj9": "maj9", "min6": "6", "maj6": "6",
           "sus2": "sus2", "sus4": "sus4", "dim7": "7", "hdim7": "7"}.get(q, "")
    return r + suf


# аккорды по тактам
BAR_CHORDS = []
for k in range(GRID.nbars):
    a, b = GRID.bar_start(k), GRID.bar_start(k + 1)
    mid = (a + b) / 2
    halves = []
    for ha, hb in ((a, mid), (mid, b)):
        ov = Counter()
        for ca, cb, lab in CHORDS:
            o = min(cb, hb) - max(ca, ha)
            if o > 0:
                ov[lab] += o
        halves.append(ov.most_common(1)[0][0] if ov else "N")
    BAR_CHORDS.append(halves)
BAR_CHORD_NAMES = [(chord_name(h[0]) if h[0] == h[1] else f"{chord_name(h[0])} → {chord_name(h[1])}") for h in BAR_CHORDS]


def find_loop(seq, valid=lambda g: True):
    """Самый частый повторяющийся кусок (длиной 1/2/4/8 тактов) → (длина, кусок, покрытие)."""
    best = None
    n = len(seq)
    for L in (1, 2, 4, 8):
        if n < 2 * L:
            continue
        cnt = Counter()
        for off in range(L):
            for i in range(off, n - L + 1, L):
                g = tuple(seq[i:i + L])
                if valid(g):
                    cnt[(off, g)] += 1
        if not cnt:
            continue
        (off, g), c = cnt.most_common(1)[0]
        cov = c * L / n
        if c >= 2 and (best is None or cov > best[2] * 1.15 or (L > best[0] and cov >= best[2] * 0.9 and len(set(g)) > len(set(best[1])))):
            best = (L, g, cov)
    return best


chord_seq = [h[0] for h in BAR_CHORDS]
chord_loop = find_loop(chord_seq, valid=lambda g: any(x not in ("N", "X") for x in g) and (len(set(g)) > 1 or len(g) == 1))
REPORT["harmony"] = {
    "chords_timeline": [{"start": round(a, 3), "end": round(b, 3), "chord": chord_name(l), "raw": l, "roman": roman(l)}
                        for a, b, l in CHORDS if b - a > 0.05],
    "chords_per_bar": [{"bar": k + 1, "chord": BAR_CHORD_NAMES[k], "roman": roman(BAR_CHORDS[k][0])} for k in range(GRID.nbars)],
    "main_loop": None,
}
if chord_loop:
    L, g, cov = chord_loop
    REPORT["harmony"]["main_loop"] = {
        "bars": L, "coverage_pct": round(cov * 100), "chords": [chord_name(x) for x in g], "roman": [roman(x) for x in g],
        "notes": [[midi_name(48 + parse_chord(x)["root"] + iv) for iv in parse_chord(x)["intervals"]] if parse_chord(x) else []
                  for x in g]}
    print(f"   ✓ главный луп аккордов ({L} такт.): {' | '.join(chord_name(x) for x in g)}  [{' '.join(roman(x) for x in g)}]")

# ---------------------------------------------------------------- 9. барабаны
step("Барабаны: паттерн, свинг, хэт-роллы, гуманизация...")
PARTS = ["kick", "snare", "hh", "toms", "ride", "crash"]
PART_RU = {"kick": "КИК", "snare": "СНЕЙР/КЛЭП", "hh": "ХЭТЫ", "toms": "ТОМЫ", "ride": "РАЙД", "crash": "КРЭШ"}
GM = {"kick": 36, "snare": 38, "hh": 42, "hh_open": 46, "toms": 47, "ride": 51, "crash": 49}
HITS = {p: [] for p in PARTS}   # dict(t, vel, decay_ms, open)
DRUM_SOURCE = None


def detect_hits(y, sr, part):
    hop = 256
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    wait = max(1, int((0.03 if part in ("hh", "ride") else 0.07) * sr / hop))
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, backtrack=True, wait=wait, units="samples")
    if len(on) == 0:
        return []
    L = int(0.04 * sr)
    peaks = np.array([np.abs(y[s:s + L]).max() if s < len(y) else 0 for s in on])
    ref = np.percentile(peaks, 95) if len(peaks) else 0
    if ref <= 1e-4:
        return []
    keep = peaks >= max(0.12 * ref, 10 ** (-48 / 20))
    fl, fh = 441, 220
    r_env = librosa.feature.rms(y=y, frame_length=fl, hop_length=fh)[0]
    out = []
    for s, pk in zip(on[keep], peaks[keep]):
        i0 = s // fh
        seg = r_env[i0:i0 + 10]
        if not len(seg):
            continue
        ip = i0 + int(np.argmax(seg))
        pv = r_env[ip]
        tail = r_env[ip:ip + int(1.5 * sr / fh)]
        below = np.where(tail < pv * 0.1)[0]
        decay = (below[0] if len(below) else len(tail)) * fh / sr * 1000
        vel = int(np.clip(127 + float(dbv(pk / ref)) * 3.0, 15, 127))
        out.append({"t": s / sr, "vel": vel, "decay_ms": round(decay, 1), "open": bool(part == "hh" and decay > 160)})
    return out


if DRUM_STEMS:
    with Guard("детекция ударов по стемам"):
        for p in PARTS:
            key = f"drums_{p}"
            if key in STEM_AUDIO and STEM_LEVEL.get(key, -99) > -55:
                HITS[p] = detect_hits(STEM_AUDIO[key], 22050, p)
        DRUM_SOURCE = "DrumSep-стемы (onset-детекция)"
if not any(HITS.values()):
    with Guard("барабаны из MIDI dettato"):
        src = "drums" if "drums" in TR else "mix"
        gm2part = {35: "kick", 36: "kick", 37: "snare", 38: "snare", 39: "snare", 40: "snare", 42: "hh", 44: "hh", 46: "hh",
                   49: "crash", 52: "crash", 55: "crash", 57: "crash", 51: "ride", 53: "ride", 59: "ride",
                   41: "toms", 43: "toms", 45: "toms", 47: "toms", 48: "toms", 50: "toms"}
        for t in TR.get(src, {}).get("tracks", []):
            if t["is_drum"]:
                for on, off, p, v in t["notes"]:
                    part = gm2part.get(int(p))
                    if part:
                        HITS[part].append({"t": float(on), "vel": int(v), "decay_ms": None, "open": int(p) == 46})
        for p in PARTS:
            HITS[p].sort(key=lambda h: h["t"])
        DRUM_SOURCE = f"MIDI dettato ({src})"

STEPS = BPB * 4
STEP_BEATS = 0.25
DRUMS = {"source": DRUM_SOURCE, "steps_per_bar": STEPS}


def hit_grid(part):
    """→ dict bar → dict step → list hits; плюс отклонения от сетки."""
    g, devs = {}, []
    spb_ms = 60000.0 / BPM
    for h in HITS[part]:
        bp = float(GRID.bar_pos(h["t"]))
        bar = int(math.floor(bp + 1e-9))
        sf_ = (bp - bar) * STEPS
        st = int(round(sf_))
        dev = (sf_ - st) * STEP_BEATS * spb_ms
        if st >= STEPS:
            st -= STEPS
            bar += 1
        h["bar"], h["step"], h["dev_ms"] = bar, st, dev
        g.setdefault(bar, {}).setdefault(st, []).append(h)
        devs.append(dev)
    return g, devs


with Guard("анализ паттерна барабанов"):
    GRIDS = {}
    for p in PARTS:
        GRIDS[p], devs = hit_grid(p)
        if HITS[p]:
            vels = [h["vel"] for h in HITS[p]]
            DRUMS.setdefault("parts", {})[p] = {
                "hits": len(HITS[p]), "hits_per_bar": round(len(HITS[p]) / max(1, GRID.nbars), 2),
                "velocity_mean": round(float(np.mean(vels)), 1), "velocity_std": round(float(np.std(vels)), 1),
                "timing_dev_ms_mean": round(float(np.mean(devs)), 1), "timing_dev_ms_std": round(float(np.std(devs)), 1),
                "decay_ms_median": round(float(np.median([h["decay_ms"] for h in HITS[p] if h["decay_ms"] is not None] or [0])), 1)}
    active_bars = [k for k in range(GRID.nbars) if sum(len(GRIDS[p].get(k, {})) for p in ("kick", "snare", "hh")) >= 2]

    def bar_sig(k):
        return tuple(tuple(sorted(GRIDS[p].get(k, {}).keys())) for p in ("kick", "snare", "hh"))

    def bar_rows(k):
        rows = {}
        for p in PARTS:
            if not HITS[p]:
                continue
            cells = []
            for s in range(STEPS):
                hs = GRIDS[p].get(k, {}).get(s, [])
                if not hs:
                    c = "."
                elif len(hs) > 1:
                    c = "r"
                elif p == "hh" and hs[0]["open"]:
                    c = "o"
                else:
                    c = "X" if hs[0]["vel"] >= 100 else "x"
                cells.append(c)
            rows[p] = "|".join("".join(cells[i:i + 4]) for i in range(0, STEPS, 4))
        return rows

    sigs = Counter(bar_sig(k) for k in active_bars)
    patterns = []
    for sig, cnt in sigs.most_common(4):
        bars = [k for k in active_bars if bar_sig(k) == sig]
        patterns.append({"count": cnt, "bars": [b + 1 for b in bars][:40], "grid": bar_rows(bars[0])})
    DRUMS["main_patterns_1bar"] = patterns
    pair_sigs = Counter()
    pair_first = {}
    if active_bars:
        start = active_bars[0]
        for k in range(start, GRID.nbars - 1, 2):
            if k in active_bars and k + 1 in active_bars:
                sg = (bar_sig(k), bar_sig(k + 1))
                pair_sigs[sg] += 1
                pair_first.setdefault(sg, k)
    if pair_sigs:
        sg, cnt = pair_sigs.most_common(1)[0]
        k = pair_first[sg]
        DRUMS["main_loop_2bars"] = {"count": cnt, "first_bar": k + 1, "grid_bar1": bar_rows(k), "grid_bar2": bar_rows(k + 1)}
    DRUMS["unique_bar_patterns"] = len(sigs)

    # half-time / положение снейра
    snare_steps = Counter(h["step"] for h in HITS["snare"])
    half = STEPS // 2
    backbeats = [s for s in range(STEPS) if s % 4 == 0 and (s // 4) % 2 == 1]
    on_half = snare_steps.get(half, 0)
    on_back = sum(snare_steps.get(s, 0) for s in backbeats)
    DRUMS["snare_main_steps"] = [s + 1 for s, _ in snare_steps.most_common(4)]
    if HITS["snare"]:
        DRUMS["feel"] = ("half-time (снейр на 3-й доле)" if on_half > on_back * 1.3 else
                         "обычный бэкбит (снейр на 2 и 4)" if on_back > on_half else "смешанный")
    # частота хэтов + роллы
    hat = [h for h in HITS["hh"]]
    if len(hat) > 8:
        bp = np.array([float(GRID.beat_pos(h["t"])) for h in hat])
        iv = np.diff(bp)
        iv = iv[(iv > 0.02) & (iv < 2.1)]
        cats = {"1/4": 1.0, "1/8": 0.5, "1/8 триоль": 1 / 3, "1/16": 0.25, "1/16 триоль": 1 / 6, "1/32": 0.125,
                "1/32 триоль": 1 / 12, "1/64": 0.0625}
        lab = []
        for x in iv:
            name, val = min(cats.items(), key=lambda kv: abs(math.log2(x / kv[1])))
            lab.append(name if abs(math.log2(x / val)) < 0.2 else "другое")
        cnt = Counter(lab)
        DRUMS["hihat_intervals"] = {k: v for k, v in cnt.most_common()}
        DRUMS["hihat_base_rate"] = max(["1/4", "1/8", "1/16"], key=lambda k: cnt.get(k, 0))
        rolls, cur = [], []
        for i, x in enumerate(np.diff(bp)):
            if 0.02 < x < 0.22:
                cur.append(i)
            else:
                if len(cur) >= 2:
                    seg = np.diff(bp)[cur]
                    name, _ = min(cats.items(), key=lambda kv: abs(math.log2(float(np.median(seg)) / kv[1])))
                    rolls.append({"bar": int(math.floor(bp[cur[0]] / BPB)) + 1, "beat": round(float(bp[cur[0]] % BPB) + 1, 2),
                                  "notes": len(cur) + 1, "type": name})
                cur = []
        DRUMS["hihat_rolls"] = {"count": len(rolls), "per_8_bars": round(len(rolls) / max(1, GRID.nbars) * 8, 2),
                                "types": dict(Counter(r["type"] for r in rolls)), "examples": rolls[:20]}
        DRUMS["open_hats"] = sum(1 for h in hat if h["open"])
    # свинг
    swing_src = "hh" if len(HITS["hh"]) > 16 else ("snare" if len(HITS["snare"]) > 16 else "kick")
    pos = np.array([float(GRID.beat_pos(h["t"])) for h in HITS[swing_src]])
    sw = {}
    if len(pos):
        f16 = (pos * 2) % 1.0
        off16 = f16[(f16 > 0.3) & (f16 < 0.8)]
        if len(off16) >= 8:
            sw["swing_16th_pct"] = round(float(np.median(off16)) * 100, 1)
        f8 = pos % 1.0
        off8 = f8[(f8 > 0.3) & (f8 < 0.8)]
        if len(off8) >= 8:
            sw["swing_8th_pct"] = round(float(np.median(off8)) * 100, 1)
        sw["measured_on"] = swing_src
        sw["hint"] = "50% = ровно по сетке, ~54-58% = лёгкий грув, 66% = триольный свинг (как MPC/FL Swing)"
    DRUMS["swing"] = sw
    alld = [h["dev_ms"] for p in ("kick", "snare", "hh") for h in HITS[p] if "dev_ms" in h]
    if alld:
        DRUMS["humanize"] = {"mean_offset_ms": round(float(np.mean(alld)), 1), "std_ms": round(float(np.std(alld)), 1),
                             "verdict": ("квантайз почти идеальный" if np.std(alld) < 6 else
                                         "лёгкая гуманизация" if np.std(alld) < 14 else "живое/ручное исполнение")}
    # акценты хэтов по шагам
    if HITS["hh"]:
        acc = {}
        for s in range(STEPS):
            v = [h["vel"] for h in HITS["hh"] if h.get("step") == s]
            if v:
                acc[s + 1] = round(float(np.mean(v)))
        DRUMS["hihat_velocity_by_step"] = acc
    # частота кика/звук
    if "drums_kick" in STEM_AUDIO and HITS["kick"]:
        yk = STEM_AUDIO["drums_kick"]
        best = sorted(HITS["kick"], key=lambda h: -h["vel"])[:12]
        spec = None
        for h in best:
            s0 = int(h["t"] * 22050)
            seg = yk[s0:s0 + int(0.25 * 22050)]
            if len(seg) < 2048:
                continue
            S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=16384))
            spec = S if spec is None else spec + S
        if spec is not None:
            f = np.fft.rfftfreq(16384, 1 / 22050)
            m = (f > 28) & (f < 200)
            fk = float(f[m][np.argmax(spec[m])])
            hi = spec[f > 3000].sum() / (spec.sum() + 1e-9)
            DRUMS["kick_sound"] = {"fundamental_hz": round(fk, 1), "note": midi_name(librosa.hz_to_midi(fk)),
                                   "click_ratio": round(float(hi), 4),
                                   "character": ("с ярким щелчком/атакой" if hi > 0.03 else "мягкий, круглый"),
                                   "decay_ms": DRUMS.get("parts", {}).get("kick", {}).get("decay_ms_median")}
    for p, key in (("snare", "drums_snare"), ("hh", "drums_hh")):
        if key in STEM_AUDIO and HITS[p]:
            c = librosa.feature.spectral_centroid(y=STEM_AUDIO[key], sr=22050)[0]
            e = librosa.feature.rms(y=STEM_AUDIO[key])[0][:len(c)]
            DRUMS.setdefault(f"{p}_sound", {})["centroid_hz"] = round(float(np.average(c[:len(e)], weights=e + 1e-9)))
REPORT["drums"] = DRUMS
if DRUMS.get("main_patterns_1bar"):
    print(f"   ✓ источник: {DRUM_SOURCE}; уникальных паттернов: {DRUMS.get('unique_bar_patterns')}; "
          f"свинг: {DRUMS.get('swing', {}).get('swing_16th_pct', '-')}%; ощущение: {DRUMS.get('feel', '-')}")
    for p, row in DRUMS["main_patterns_1bar"][0]["grid"].items():
        print(f"      {PART_RU[p]:<11}|{row}|")

# ---------------------------------------------------------------- 10. 808 / бас
step("808 / бас: ноты, глайды, длина, дисторшн, сайдчейн...")
BASS = {}
with Guard("анализ баса"):
    bn = pitched_notes("bass", max_pitch=64)
    if len(bn) == 0:
        bn = pitched_notes("mix", max_pitch=52)
    if len(bn):
        durs_beats = [(off - on) / (60 / BPM) for on, off, p, v in bn]
        pcs = Counter()
        for on, off, p, v in bn:
            pcs[int(p) % 12] += off - on
        tot = sum(pcs.values())
        BASS["notes_count"] = int(len(bn))
        BASS["range"] = f"{midi_name(bn[:, 2].min())} – {midi_name(bn[:, 2].max())}"
        BASS["top_notes"] = [{"note": nn(pc), "share_pct": round(v / tot * 100, 1),
                              "degree": ROMAN[(pc - KEY["tonic"]) % 12] if KEY else None} for pc, v in pcs.most_common(6)]
        BASS["median_length_beats"] = round(float(np.median(durs_beats)), 2)
        BASS["notes_per_bar"] = round(len(bn) / max(1, GRID.nbars), 2)
        BASS["octave_hint"] = f"основная октава: {Counter(int(p) // 12 - 1 for p in bn[:, 2]).most_common(1)[0][0]}"
        BASS["length_character"] = ("длинные тянущиеся 808 (sustain)" if np.median(durs_beats) > 1.0 else
                                    "средние ноты" if np.median(durs_beats) > 0.45 else "короткие панчевые ноты")
        bass_seq = [nn(int(p)) for on, off, p, v in bn]
        BASS["first_32_notes"] = bass_seq[:32]
        # ритм баса в главном такте
        bgrid = Counter()
        for on, off, p, v in bn:
            bp = float(GRID.bar_pos(on))
            bgrid[int(round((bp - math.floor(bp)) * STEPS)) % STEPS] += 1
        BASS["rhythm_steps_frequency"] = {s + 1: c for s, c in sorted(bgrid.items())}
        # совпадение с киком
        if HITS["kick"]:
            kt = np.array([h["t"] for h in HITS["kick"]])
            bt = bn[:, 0]
            with_k = np.mean([np.min(np.abs(kt - t)) < 0.035 for t in bt])
            k_with = np.mean([np.min(np.abs(bt - t)) < 0.035 for t in kt])
            BASS["bass_on_kick_pct"] = round(float(with_k) * 100, 1)
            BASS["kicks_with_bass_pct"] = round(float(k_with) * 100, 1)
            BASS["kick_relation"] = ("808 почти всегда вместе с киком" if with_k > 0.65 else
                                     "808 частично совпадает с киком" if with_k > 0.35 else "808 играет независимо от кика")
    if "bass" in STEM_AUDIO:
        yb = librosa.resample(STEM_AUDIO["bass"], orig_sr=22050, target_sr=11025)
        f0, vflag, _ = librosa.pyin(yb, fmin=28, fmax=400, sr=11025, frame_length=2048, hop_length=256)
        mf = librosa.hz_to_midi(f0)
        hop_s = 256 / 11025
        glides = []
        voiced = ~np.isnan(mf)
        mfs = mf.copy()
        mfs[voiced] = sps.medfilt(np.nan_to_num(mf), 5)[voiced]
        i, n = 0, len(mfs)
        W = int(0.18 / hop_s)
        while i < n - W:
            if voiced[i] and voiced[i:i + W].all():
                d = mfs[i + W] - mfs[i]
                if abs(d) >= 1.5:
                    j = i + W
                    while j + 1 < n and voiced[j + 1] and np.sign(mfs[j + 1] - mfs[j]) == np.sign(d) and abs(mfs[j + 1] - mfs[j]) > 0.02:
                        j += 1
                    mids = mfs[i + 1:j]
                    lo, hi_ = sorted((mfs[i], mfs[j]))
                    if np.sum((mids > lo + 0.3) & (mids < hi_ - 0.3)) >= 2:
                        glides.append({"time_s": round(i * hop_s, 2), "bar": GRID.bar_of(i * hop_s) + 1,
                                       "from": midi_name(mfs[i]), "to": midi_name(mfs[j]),
                                       "semitones": round(float(mfs[j] - mfs[i]), 1),
                                       "duration_ms": round((j - i) * hop_s * 1000)})
                        i = j + 1
                        continue
            i += 1
        BASS["glides"] = {"count": len(glides), "per_8_bars": round(len(glides) / max(1, GRID.nbars) * 8, 2),
                          "typical_interval": Counter(int(round(abs(g["semitones"]))) for g in glides).most_common(3),
                          "examples": glides[:20]}
        cents = (mf[voiced] - np.round(mf[voiced])) * 100
        if len(cents):
            BASS["tuning_offset_cents"] = round(float(np.median(cents)), 1)
        freqs, psd = sps.welch(STEM_AUDIO["bass"], fs=22050, nperseg=8192)
        sub = psd[(freqs >= 20) & (freqs < 120)].sum()
        har = psd[(freqs >= 120) & (freqs < 2000)].sum()
        ratio = har / (sub + 1e-12)
        BASS["harmonics_to_sub_ratio"] = round(float(ratio), 3)
        BASS["distortion"] = ("сильно перегруженный/дисторшн 808" if ratio > 0.6 else
                              "заметная сатурация" if ratio > 0.25 else "чистый саб")
        BASS["sub_peak_hz"] = round(float(freqs[(freqs >= 20) & (freqs < 120)][np.argmax(psd[(freqs >= 20) & (freqs < 120)])]), 1)
        BASS["type_guess"] = ("808 (длинный саб с питчем)" if BASS.get("median_length_beats", 0) > 0.6 and ratio < 1.5
                              else "синт-бас / бас-гитара")


def sidechain(y, sr, kick_times):
    hop = int(0.005 * sr)
    env = dbv(librosa.feature.rms(y=y, frame_length=hop * 4, hop_length=hop)[0])
    pre, post = 12, 80
    segs = [env[int(t / 0.005) - pre:int(t / 0.005) + post] for t in kick_times
            if int(t / 0.005) - pre >= 0 and int(t / 0.005) + post < len(env)]
    if len(segs) < 8:
        return None
    m = np.median(np.array(segs), 0)
    base = float(np.median(m[:pre - 2]))
    after = m[pre:pre + 50]
    dip = base - float(after.min())
    imin = int(np.argmin(after))
    rec = next((k for k in range(imin, len(m) - pre) if m[pre + k] >= base - 1.0), None)
    return {"dip_db": round(dip, 1), "min_at_ms": imin * 5, "recover_ms": (rec * 5 if rec is not None else None),
            "detected": dip >= 3.0}


with Guard("сайдчейн"):
    if HITS["kick"]:
        kt = [h["t"] for h in HITS["kick"]]
        sc = {}
        for s in ("other", "piano", "guitar", "bass"):
            if s in STEM_AUDIO and s in ACTIVE:
                rr = sidechain(STEM_AUDIO[s], 22050, kt)
                if rr:
                    sc[s] = rr
        BASS["sidechain"] = sc
REPORT["bass_808"] = BASS
if BASS:
    print(f"   ✓ {BASS.get('type_guess', '')}; {BASS.get('length_character', '')}; глайдов: "
          f"{BASS.get('glides', {}).get('count', 0)}; {BASS.get('distortion', '')}; {BASS.get('kick_relation', '')}")

# ---------------------------------------------------------------- 11. мелодия и структура
step("Мелодия и структура (секции по тактам)...")
MELODY = {}
with Guard("анализ мелодии"):
    cands = [(s, STEM_LEVEL.get(s, -99)) for s in ("other", "piano", "guitar") if len(pitched_notes(s))]
    if not cands and len(pitched_notes("mix", 127)):
        cands = [("mix", 0)]
    cands.sort(key=lambda x: -x[1])
    for s, lvl in cands:
        n = pitched_notes(s)
        if s == "mix":
            n = n[n[:, 2] > 52]
        if not len(n):
            continue
        poly = []
        for t in np.linspace(n[0, 0], n[-1, 1], 400):
            poly.append(int(np.sum((n[:, 0] <= t) & (n[:, 1] > t))))
        poly = np.array(poly)
        pcs = Counter()
        for on, off, p, v in n:
            pcs[int(p) % 12] += off - on
        tot = sum(pcs.values())
        # длина лупа мелодии
        roll = np.zeros((GRID.nbars, 12, STEPS))
        for on, off, p, v in n:
            bp = float(GRID.bar_pos(on))
            b = int(math.floor(bp))
            if 0 <= b < GRID.nbars:
                roll[b, int(p) % 12, int((bp - b) * STEPS) % STEPS] = 1
        loopL = None
        for L in (1, 2, 4, 8):
            sims = []
            for b in range(GRID.nbars - L):
                a1, a2 = roll[b].ravel(), roll[b + L].ravel()
                if a1.sum() and a2.sum():
                    sims.append(a1 @ a2 / math.sqrt(a1.sum() * a2.sum()))
            if sims and np.median(sims) > 0.6:
                loopL = L
                break
        insts = [t["name"] for t in TR.get(s, {}).get("tracks", []) if not t["is_drum"]]
        MELODY[s] = {"level_dbfs": lvl, "notes": int(len(n)), "range": f"{midi_name(n[:, 2].min())} – {midi_name(n[:, 2].max())}",
                     "median_pitch": midi_name(np.median(n[:, 2])), "notes_per_bar": round(len(n) / max(1, GRID.nbars), 1),
                     "avg_polyphony": round(float(poly[poly > 0].mean()) if (poly > 0).any() else 0, 2),
                     "texture": ("аккорды/пэды (многоголосие)" if (poly[poly > 0].mean() if (poly > 0).any() else 0) > 2.2 else
                                 "мелодия + подголоски" if (poly[poly > 0].mean() if (poly > 0).any() else 0) > 1.4 else "одноголосная мелодия/лид"),
                     "median_note_length_beats": round(float(np.median((n[:, 1] - n[:, 0]) / (60 / BPM))), 2),
                     "top_notes": [{"note": nn(pc), "share_pct": round(v / tot * 100, 1)} for pc, v in pcs.most_common(7)],
                     "loop_length_bars": loopL, "dettato_instruments": insts}
    REPORT["melody"] = MELODY
    if MELODY:
        main = next(iter(MELODY))
        print(f"   ✓ главный мелодический стем: {main}; {MELODY[main]['texture']}; диапазон {MELODY[main]['range']}; "
              f"луп {MELODY[main]['loop_length_bars']} такт.")

SECTIONS = []
BAR_ACT = {}
with Guard("структура"):
    y22 = librosa.resample(MIX_MONO, orig_sr=SR, target_sr=22050)
    hop = 512
    ft = librosa.frames_to_time(np.arange(1 + len(y22) // hop), sr=22050, hop_length=hop)
    ch = librosa.feature.chroma_cqt(y=y22, sr=22050, hop_length=hop)
    mf = librosa.feature.mfcc(y=y22, sr=22050, hop_length=hop, n_mfcc=13)
    nb = GRID.nbars
    feats, bar_db = [], []
    for k in range(nb):
        a, b = GRID.bar_start(k), GRID.bar_start(k + 1)
        m = (ft[:ch.shape[1]] >= a) & (ft[:ch.shape[1]] < b)
        if not m.any():
            m = np.zeros(ch.shape[1], bool)
            m[min(ch.shape[1] - 1, int(max(a, 0) * 22050 / hop))] = True
        feats.append(np.concatenate([ch[:, m].mean(1), mf[:, m[:mf.shape[1]]].mean(1) if m[:mf.shape[1]].any() else np.zeros(13)]))
        seg = y22[max(0, int(a * 22050)):max(0, int(b * 22050))]
        bar_db.append(float(dbv(rms(seg) + 1e-9)))
    for s in ("vocals", "drums", "bass", "other", "piano", "guitar"):
        if s in STEM_AUDIO:
            BAR_ACT[s] = [float(dbv(rms(STEM_AUDIO[s][max(0, int(GRID.bar_start(k) * 22050)):max(0, int(GRID.bar_start(k + 1) * 22050))]) + 1e-9))
                          for k in range(nb)]
    F = np.array(feats)
    if BAR_ACT:
        A = np.array([BAR_ACT[s] for s in BAR_ACT]).T
        F = np.concatenate([F, A / 10.0], 1)
    F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
    S = Fn @ Fn.T
    K = 4
    nov = np.zeros(nb)
    for i in range(K, nb - K + 1):
        past, fut = S[i - K:i, i - K:i].mean(), S[i:i + K, i:i + K].mean()
        cross = S[i - K:i, i:i + K].mean()
        nov[i] = (past + fut) / 2 - cross
    thr = nov.mean() + 0.5 * nov.std()
    bounds = [0]
    for i in np.argsort(-nov):
        if nov[i] < thr or nov[i] <= 0:
            break
        j = int(i)
        sn = int(round(j / 4) * 4)
        if abs(sn - j) <= 1 and 0 < sn < nb:
            j = sn
        if all(abs(j - b) >= 4 for b in bounds) and nb - j >= 2:
            bounds.append(j)
    bounds = sorted(bounds) + [nb]
    segs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]
    from scipy.cluster.hierarchy import linkage, fcluster
    means = np.array([F[a:b].mean(0) for a, b in segs])
    if len(segs) > 1:
        Z = linkage(means, method="average", metric="cosine")
        cl = fcluster(Z, t=0.35, criterion="distance")
    else:
        cl = np.array([1])
    letters, lab_of = {}, []
    for c in cl:
        if c not in letters:
            letters[c] = "ABCDEFGHIJ"[len(letters) % 10]
        lab_of.append(letters[c])
    en = np.array([np.mean(bar_db[a:b]) for a, b in segs])
    lo, hi = en.min(), en.max()
    energy10 = [int(round(1 + 9 * (e - lo) / (hi - lo + 1e-9))) for e in en]
    cl_en = {}
    for l, e in zip(lab_of, en):
        cl_en.setdefault(l, []).append(e)
    repeated = {l: np.mean(v) for l, v in cl_en.items() if len(v) >= 2}
    hook_letter = max(repeated, key=repeated.get) if repeated else lab_of[int(np.argmax(en))]
    drums_med = np.median(BAR_ACT["drums"]) if "drums" in BAR_ACT else None
    for i, ((a, b), l) in enumerate(zip(segs, lab_of)):
        act = []
        for s, arr in BAR_ACT.items():
            v = float(np.mean(arr[a:b]))
            if v > -42 and v > max(arr) - 22:
                act.append(s)
        drums_v = float(np.mean(BAR_ACT["drums"][a:b])) if "drums" in BAR_ACT else 0
        if i == 0 and en[i] < np.median(en) and (b - a) <= 8:
            name = "Интро"
        elif i == len(segs) - 1 and en[i] < np.median(en) and len(segs) > 2:
            name = "Аутро"
        elif l == hook_letter:
            name = "Хук/Припев"
        elif drums_med is not None and drums_v < drums_med - 12:
            name = "Брейк/Бридж"
        else:
            name = "Куплет"
        stop = False
        if "drums" in BAR_ACT and a > 0 and drums_med is not None:
            stop = BAR_ACT["drums"][a - 1] < drums_med - 12
        SECTIONS.append({"label": name, "letter": l, "bar_start": a + 1, "bar_end": b, "bars": b - a,
                         "time_start": round(max(0.0, GRID.bar_start(a)), 2), "time_end": round(min(DUR, GRID.bar_start(b)), 2),
                         "energy_1_10": energy10[i], "active_stems": act, "vocals": "vocals" in act,
                         "drum_stop_before": bool(stop)})
    REPORT["structure"] = {"sections": SECTIONS, "bar_rms_db": [round(x, 1) for x in bar_db],
                           "stem_activity_db_per_bar": {k: [round(x, 1) for x in v] for k, v in BAR_ACT.items()}}
    print("   ✓ " + " → ".join(f"{s['label']}({s['bars']})" for s in SECTIONS))

# ---------------------------------------------------------------- 12. сведение
step("Сведение/мастер: громкость, динамика, стерео, частотный баланс...")
MIXA = {}
with Guard("анализ сведения"):
    import pyloudnorm as pyln
    meter = pyln.Meter(SR)
    lufs = float(meter.integrated_loudness(MIX_ST.T))
    st = []
    win, hopw = 3 * SR, SR
    for s in range(0, max(1, MIX_ST.shape[1] - win), hopw):
        with Guard("short-term"):
            v = meter.integrated_loudness(MIX_ST[:, s:s + win].T)
            if np.isfinite(v):
                st.append(v)
    st = np.array(st) if st else np.array([lufs])
    stg = st[st > max(-70, lufs - 20)]
    tp = max(float(np.abs(soxr.resample(MIX_ST[c], SR, SR * 4)).max()) for c in range(MIX_ST.shape[0]))
    peak = float(np.abs(MIX_ST).max())
    rms_db = float(dbv(rms(MIX_MONO)))
    L, R = MIX_ST[0], MIX_ST[1] if MIX_ST.shape[0] > 1 else MIX_ST[0]
    M, Sd = (L + R) / 2, (L - R) / 2
    corr = float(np.corrcoef(L, R)[0, 1]) if np.std(R) > 0 and np.std(L) > 0 else 1.0
    MIXA.update({"integrated_lufs": round(lufs, 1), "short_term_lufs_max": round(float(st.max()), 1),
                 "loudness_range_lu": round(float(np.percentile(stg, 95) - np.percentile(stg, 10)), 1) if len(stg) > 2 else None,
                 "true_peak_dbtp": round(float(dbv(tp)), 2), "sample_peak_dbfs": round(float(dbv(peak)), 2),
                 "rms_dbfs": round(rms_db, 1), "crest_factor_db": round(float(dbv(peak)) - rms_db, 1),
                 "plr_db": round(float(dbv(tp)) - lufs, 1),
                 "clipped_samples": int(np.sum(np.abs(MIX_ST) >= 0.999)),
                 "stereo_correlation": round(corr, 3),
                 "side_to_mid_db": round(float(dbv(rms(Sd) + 1e-9) - dbv(rms(M) + 1e-9)), 1)})
    bands = [("sub 20-60", 20, 60), ("bass 60-250", 60, 250), ("low-mid 250-500", 250, 500), ("mid 500-2k", 500, 2000),
             ("high-mid 2k-6k", 2000, 6000), ("air 6k-20k", 6000, 20000)]
    freqs, psd = sps.welch(MIX_MONO, fs=SR, nperseg=16384)
    tot = psd[(freqs >= 20) & (freqs < 20000)].sum()
    MIXA["spectral_balance_pct"] = {n: round(float(psd[(freqs >= a) & (freqs < b)].sum() / tot * 100), 2) for n, a, b in bands}
    width = {}
    for n, a, b in [("sub <120", 20, 120), ("low 120-500", 120, 500), ("mid 500-4k", 500, 4000), ("high >4k", 4000, 20000)]:
        sos = sps.butter(4, [a, min(b, SR / 2 - 100)], btype="band", fs=SR, output="sos")
        mb, sb = sps.sosfilt(sos, M), sps.sosfilt(sos, Sd)
        width[n] = round(float(dbv(rms(sb) + 1e-9) - dbv(rms(mb) + 1e-9)), 1)
    MIXA["stereo_width_side_minus_mid_db"] = width
    MIXA["sub_is_mono"] = width["sub <120"] < -20
    centers = 1000 * 2 ** (np.arange(-17, 14) / 3)
    curve = []
    for fc in centers:
        a, b = fc / 2 ** (1 / 6), fc * 2 ** (1 / 6)
        m = (freqs >= a) & (freqs < b)
        curve.append(float(10 * np.log10(psd[m].mean() + 1e-20)) if m.any() else -120.0)
    curve = np.array(curve)
    curve -= curve.max()
    sel = (centers >= 100) & (centers <= 10000)
    tilt = float(np.polyfit(np.log2(centers[sel]), curve[sel], 1)[0])
    MIXA["eq_curve_third_octave_db"] = {f"{int(round(fc))}Hz": round(v, 1) for fc, v in zip(centers, curve)}
    MIXA["spectral_tilt_db_per_octave"] = round(tilt, 2)
    MIXA["brightness"] = ("тёмный/тёплый" if tilt < -5.5 else "сбалансированный" if tilt < -3.5 else "яркий")
    c = librosa.feature.spectral_centroid(y=y22, sr=22050)[0]
    MIXA["spectral_centroid_hz"] = round(float(np.median(c)))
    if STEMS:
        lv = {}
        for s in STEMS:
            if s in ACTIVE:
                y, _ = load(STEMS[s], mono=False)
                v = float(meter.integrated_loudness(y.T))
                if np.isfinite(v):
                    lv[s] = round(v - lufs, 1)
        MIXA["stem_loudness_relative_to_mix_lu"] = lv
    with open(f"{OUT}/eq_curve_third_octave.csv", "w") as fh:
        fh.write("freq_hz,level_db\n")
        for fc, v in zip(centers, curve):
            fh.write(f"{fc:.1f},{v:.2f}\n")
REPORT["mix"] = MIXA
if MIXA:
    print(f"   ✓ {MIXA.get('integrated_lufs')} LUFS, TP {MIXA.get('true_peak_dbtp')} dBTP, "
          f"LRA {MIXA.get('loudness_range_lu')} LU, {MIXA.get('brightness')}")

# ---------------------------------------------------------------- 13. AI-теги (CLAP)
step("AI-теги: жанр, вайб, инструменты (LAION CLAP music)...")
TAGS = {}
GENRES = ["trap", "dark trap", "melodic trap", "UK drill", "NY / Brooklyn drill", "boom bap hip hop", "lo-fi hip hop", "phonk",
          "drift phonk", "memphis rap", "plugg", "pluggnb", "rage beat", "jersey club", "detroit rap beat", "west coast g-funk",
          "cloud rap", "emo rap", "trap soul R&B", "R&B", "afrobeats", "amapiano", "dancehall", "reggaeton", "baile funk",
          "house", "deep house", "techno", "drum and bass", "dubstep", "future bass", "hyperpop", "synthwave", "pop",
          "rock", "jazz hip hop", "orchestral cinematic", "ambient", "EDM", "grime", "trap metal", "hip hop"]
MOODS = ["dark", "sad", "melancholic", "aggressive", "energetic", "happy", "chill", "dreamy", "epic", "romantic",
         "mysterious", "scary", "hypnotic", "uplifting", "nostalgic", "sexy", "triumphant", "anxious", "spacey"]
INSTR = ["piano", "electric piano rhodes", "bells", "music box", "synth pluck", "synth lead", "synth pad", "strings",
         "violin", "cello", "choir", "vocal chops", "flute", "acoustic guitar", "electric guitar", "distorted guitar",
         "brass", "trumpet", "saxophone", "organ", "harp", "marimba", "kalimba", "808 bass", "synth bass", "bass guitar",
         "sitar", "koto", "arpeggiator", "orchestral hits", "soul vocal sample", "vinyl crackle", "cowbell", "pan flute",
         "accordion", "glockenspiel", "celesta", "horn section", "plucked strings pizzicato", "theremin"]
PROD = ["lo-fi vintage sound", "clean modern production", "heavy distorted 808", "reverb-heavy atmospheric", "dry and punchy",
        "wide stereo", "sample-based", "minimal sparse arrangement", "dense layered arrangement", "tape saturation",
        "sidechain pumping", "bitcrushed", "pitched down slowed", "fast hi-hat rolls"]
if "y22" not in dir():
    y22 = librosa.resample(MIX_MONO, orig_sr=SR, target_sr=22050)
with Guard("CLAP"):
    from transformers import ClapModel, ClapProcessor
    import torch.nn.functional as Fnn
    clap = ClapModel.from_pretrained(CLAP_MODEL).to(device).eval()
    cproc = ClapProcessor.from_pretrained(CLAP_MODEL)
    scale = float(clap.logit_scale_a.exp()) if hasattr(clap, "logit_scale_a") else 30.0

    def _feat(out):
        return out if torch.is_tensor(out) else getattr(out, "pooler_output", out[0])

    def clap_audio(y, sr):
        y48 = librosa.resample(y, orig_sr=sr, target_sr=48000) if sr != 48000 else y
        win = 10 * 48000
        nwin = int(min(12, max(1, len(y48) // win)))
        starts = np.linspace(0, max(0, len(y48) - win), nwin).astype(int)
        chunks = [y48[s:s + win] for s in starts]
        try:
            inp = cproc(audio=chunks, sampling_rate=48000, return_tensors="pt")
        except Exception:
            inp = cproc(audios=chunks, sampling_rate=48000, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items() if torch.is_tensor(v)}
        with torch.no_grad():
            e = Fnn.normalize(_feat(clap.get_audio_features(**inp)), dim=-1).mean(0)
        return Fnn.normalize(e, dim=-1)

    def clap_rank(aemb, labels, template, k=5):
        inp = cproc(text=[template.format(l) for l in labels], return_tensors="pt", padding=True)
        inp = {kk: v.to(device) for kk, v in inp.items() if torch.is_tensor(v)}
        with torch.no_grad():
            t = Fnn.normalize(_feat(clap.get_text_features(**inp)), dim=-1)
        sims = t @ aemb
        pr = torch.softmax(sims * scale, 0).cpu().numpy()
        o = np.argsort(-pr)[:k]
        return [[labels[i], round(float(pr[i]) * 100, 1)] for i in o]

    a_mix = clap_audio(y22, 22050)
    TAGS["genre"] = clap_rank(a_mix, GENRES, "a {} beat", 7)
    TAGS["mood"] = clap_rank(a_mix, MOODS, "{} music", 6)
    TAGS["instruments"] = clap_rank(a_mix, INSTR, "music with {}", 10)
    TAGS["production"] = clap_rank(a_mix, PROD, "{} music production", 6)
    per_stem = {}
    for s in ("other", "piano", "guitar", "vocals", "bass"):
        if s in STEM_AUDIO and s in ACTIVE:
            per_stem[s] = clap_rank(clap_audio(STEM_AUDIO[s], 22050), INSTR, "the sound of {}", 4)
    TAGS["instrument_per_stem"] = per_stem
    if "drums_snare" in STEM_AUDIO and "drums_snare" in ACTIVE:
        TAGS["snare_type"] = clap_rank(clap_audio(STEM_AUDIO["drums_snare"], 22050),
                                       ["snare drum", "hand clap", "rimshot", "finger snap", "layered snare and clap"], "a {} hit", 3)
    if "drums_kick" in STEM_AUDIO and "drums_kick" in ACTIVE:
        TAGS["kick_type"] = clap_rank(clap_audio(STEM_AUDIO["drums_kick"], 22050),
                                      ["punchy trap kick", "distorted kick", "deep boomy kick", "acoustic kick drum",
                                       "boom bap kick", "hardstyle kick", "house kick"], "a {}", 3)
    if "drums" in STEM_AUDIO:
        TAGS["drum_kit_style"] = clap_rank(clap_audio(STEM_AUDIO["drums"], 22050),
                                           ["trap 808 drum kit", "drill drum kit", "boom bap dusty drum break", "acoustic live drums",
                                            "lo-fi drums", "phonk cowbell drums", "house drum machine", "jersey club drums",
                                            "afrobeats percussion"], "{}", 4)
    del clap
    free_gpu()
    print(f"   ✓ жанр: {', '.join(f'{g} {p}%' for g, p in TAGS['genre'][:3])}; вайб: {', '.join(m for m, _ in TAGS['mood'][:3])}")

# Essentia в отдельном процессе (TensorFlow не дружит с torch в одном процессе)
ESS_RUNNER = r'''
import sys, json, os, urllib.request
import numpy as np
import essentia
essentia.log.warningActive = False
import essentia.standard as es
mix, out, mdir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(mdir, exist_ok=True)
res = {}
def get(rel):
    p = os.path.join(mdir, os.path.basename(rel))
    if not os.path.exists(p):
        req = urllib.request.Request("https://essentia.upf.edu/models/" + rel, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(p, "wb") as f:
            f.write(r.read())
    return p
a44 = es.MonoLoader(filename=mix, sampleRate=44100)()
for prof in ["edma", "bgate", "temperley", "krumhansl", "shaath"]:
    try:
        k, s, st = es.KeyExtractor(profileType=prof)(a44)
        res.setdefault("key", {})[prof] = {"key": k, "scale": s, "strength": round(float(st), 3)}
    except Exception as e:
        res.setdefault("errors", []).append(f"key {prof}: {e}")
try:
    d, _ = es.Danceability()(a44)
    res["danceability_dfa_0_3"] = round(float(d), 3)
except Exception as e:
    res.setdefault("errors", []).append(f"danceability: {e}")
try:
    bpm, _, conf, _, _ = es.RhythmExtractor2013(method="multifeature")(a44)
    res["bpm"] = round(float(bpm), 2); res["bpm_confidence"] = round(float(conf), 2)
except Exception as e:
    res.setdefault("errors", []).append(f"bpm: {e}")
try:
    a16 = es.MonoLoader(filename=mix, sampleRate=16000, resampleQuality=4)()
    emb = es.TensorflowPredictEffnetDiscogs(graphFilename=get("feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb"),
                                            output="PartitionedCall:1")(a16)
    heads = {"genre_discogs400": "genre_discogs400/genre_discogs400-discogs-effnet-1",
             "mood_theme": "mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1",
             "instruments": "mtg_jamendo_instrument/mtg_jamendo_instrument-discogs-effnet-1",
             "danceability": "danceability/danceability-discogs-effnet-1",
             "voice_instrumental": "voice_instrumental/voice_instrumental-discogs-effnet-1",
             "mood_aggressive": "mood_aggressive/mood_aggressive-discogs-effnet-1",
             "mood_sad": "mood_sad/mood_sad-discogs-effnet-1",
             "mood_party": "mood_party/mood_party-discogs-effnet-1",
             "mood_relaxed": "mood_relaxed/mood_relaxed-discogs-effnet-1"}
    for name, base in heads.items():
        try:
            meta = json.load(open(get("classification-heads/" + base + ".json")))
            inp = meta["schema"]["inputs"][0]["name"]
            outs = meta["schema"]["outputs"]
            o = next((x["name"] for x in outs if x.get("output_purpose") == "predictions"), outs[0]["name"])
            pred = es.TensorflowPredict2D(graphFilename=get("classification-heads/" + base + ".pb"), input=inp, output=o)(emb).mean(0)
            cls = meta["classes"]
            top = np.argsort(-pred)[:10]
            res[name] = [[cls[i], round(float(pred[i]) * 100, 1)] for i in top]
        except Exception as e:
            res.setdefault("errors", []).append(f"{name}: {e}")
except Exception as e:
    res.setdefault("errors", []).append(f"effnet: {e}")
json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
'''
with Guard("Essentia"):
    with open(f"{WORK}/essentia_runner.py", "w") as fh:
        fh.write(ESS_RUNNER)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="3")
    rr = subprocess.run([sys.executable, f"{WORK}/essentia_runner.py", MIX, f"{WORK}/essentia.json", f"{WORK}/models/essentia"],
                        env=env, capture_output=True, text=True, timeout=1800)
    if os.path.exists(f"{WORK}/essentia.json"):
        TAGS["essentia"] = json.load(open(f"{WORK}/essentia.json"))
        e = TAGS["essentia"]
        print(f"   ✓ Essentia: ключ edma={e.get('key', {}).get('edma')}; жанр: "
              f"{', '.join(g for g, _ in e.get('genre_discogs400', [])[:3])}")
    else:
        print("   ⚠️ Essentia не запустилась (не критично):", (rr.stderr or "")[-300:])
if KEY and TAGS.get("essentia", {}).get("key"):
    votes = Counter()
    for prof, v in TAGS["essentia"]["key"].items():
        k = v["key"] + ("m" if v["scale"] == "minor" else "")
        votes[k] += 1
    KEY["essentia_votes"] = dict(votes)
REPORT["tags"] = TAGS


# ---------------------------------------------------------------- 14. MIDI-файлы
step("Запись MIDI (оригинальный тайминг + на сетке BPM)...")
MIDI_FILES = []
key_number = (KEY["tonic"] + (12 if KEY["minor"] else 0)) if KEY else None


def write_midi(path, tracks, on_grid=True, quant=True):
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(BPM))
    pm.time_signature_changes.append(pretty_midi.TimeSignature(BPB, 4, 0))
    if key_number is not None:
        pm.key_signature_changes.append(pretty_midi.KeySignature(key_number, 0))
    q = 60.0 / BPM / 4
    for name, program, is_drum, notes in tracks:
        inst = pretty_midi.Instrument(program=0 if is_drum else int(program) % 128, is_drum=bool(is_drum), name=str(name)[:40])
        for on, off, pitch, vel in notes:
            if on_grid:
                a = float(GRID.beat_pos(on)) * 60 / BPM
                b = float(GRID.beat_pos(off)) * 60 / BPM
                if quant:
                    a = round(a / q) * q
                    b = a + q / 2 if is_drum else max(a + q, round(b / q) * q)
            else:
                a, b = float(on), float(off)
            if a < 0:
                continue
            if b <= a:
                b = a + 0.05
            inst.notes.append(pretty_midi.Note(velocity=int(np.clip(vel, 1, 127)), pitch=int(np.clip(pitch, 0, 127)),
                                               start=a, end=b))
        if inst.notes:
            pm.instruments.append(inst)
    if pm.instruments:
        pm.write(path)
        MIDI_FILES.append(os.path.basename(path))
        return True
    return False


ALL = []
with Guard("MIDI dettato"):
    for name, d in TR.items():
        tr = [(f"{name}: {t['name']}", t["program"], t["is_drum"], t["notes"]) for t in d["tracks"]]
        write_midi(f"{OUT}/midi/dettato_{name}_original_timing.mid", tr, on_grid=False)
        write_midi(f"{OUT}/midi/dettato_{name}_grid_{BPM}bpm.mid", tr)
        if name in ("bass", "other", "piano", "guitar", "vocals"):
            ALL += [(f"{name}: {t['name']}", t["program"], t["is_drum"], t["notes"]) for t in d["tracks"]]
drum_tracks = []
with Guard("MIDI барабанов"):
    for p in PARTS:
        notes = []
        for h in HITS[p]:
            pitch = GM["hh_open"] if (p == "hh" and h["open"]) else GM[p]
            notes.append((h["t"], h["t"] + 0.08, pitch, h["vel"]))
        if notes:
            PART_EN = {"kick": "Kick", "snare": "Snare", "hh": "HiHat", "toms": "Toms", "ride": "Ride", "crash": "Crash"}
            drum_tracks.append((f"Drums {PART_EN[p]}", 0, True, np.array(notes)))  # mido пишет имена latin-1: кириллица ломает MIDI
    if drum_tracks:
        write_midi(f"{OUT}/midi/drums_from_stems_grid_{BPM}bpm.mid", drum_tracks)
        write_midi(f"{OUT}/midi/drums_from_stems_original_timing.mid", drum_tracks, on_grid=False)
        ALL += drum_tracks
    loop = DRUMS.get("main_loop_2bars")
    if loop:
        k0 = loop["first_bar"] - 1
        t0, t1 = GRID.bar_start(k0), GRID.bar_start(k0 + 2)
        lt = []
        for name, prog, dr, n in drum_tracks:
            sel = n[(n[:, 0] >= t0 - 0.03) & (n[:, 0] < t1 - 0.03)].copy()
            if len(sel):
                shift = float(GRID.beat_pos(t0)) * 60 / BPM
                lt.append((name, prog, dr, sel, shift))
        pm = pretty_midi.PrettyMIDI(initial_tempo=float(BPM))
        pm.time_signature_changes.append(pretty_midi.TimeSignature(BPB, 4, 0))
        q = 60.0 / BPM / 4
        for name, prog, dr, sel, shift in lt:
            inst = pretty_midi.Instrument(program=0, is_drum=True, name=name)
            for on, off, pitch, vel in sel:
                a = max(0.0, round((float(GRID.beat_pos(on)) * 60 / BPM - shift) / q) * q)
                inst.notes.append(pretty_midi.Note(int(vel), int(pitch), a, a + q / 2))
            pm.instruments.append(inst)
        pm.write(f"{OUT}/midi/drum_loop_main_2bars.mid")
        MIDI_FILES.append("drum_loop_main_2bars.mid")
with Guard("MIDI аккордов"):
    cn, bn_ = [], []
    for k in range(GRID.nbars):
        for half in (0, 1):
            lab = BAR_CHORDS[k][half]
            c = parse_chord(lab)
            if not c:
                continue
            a = GRID.time_of_beat(k * BPB + half * BPB / 2)
            b = GRID.time_of_beat(k * BPB + (half + 1) * BPB / 2)
            base = 48 + c["root"] if c["root"] <= 7 else 36 + c["root"]
            for iv in c["intervals"]:
                cn.append((float(a), float(b), base + iv if iv < 12 else base + iv, 80))
            bn_.append((float(a), float(b), 24 + 12 + c["bass"], 90))
    if cn:
        merged = []
        for t in sorted(cn):
            if merged and merged[-1][2] == t[2] and abs(merged[-1][1] - t[0]) < 1e-3:
                merged[-1] = (merged[-1][0], t[1], t[2], t[3])
            else:
                merged.append(t)
        ch_tr = [("Chords (block)", 0, False, np.array(merged)), ("Chord roots (bass)", 38, False, np.array(bn_))]
        write_midi(f"{OUT}/midi/chords_progression_grid_{BPM}bpm.mid", ch_tr)
        ALL = ch_tr + ALL
with Guard("ALL_IN_ONE"):
    if ALL:
        write_midi(f"{OUT}/midi/ALL_IN_ONE_grid_{BPM}bpm.mid", ALL)
print(f"   ✓ MIDI-файлов: {len(MIDI_FILES)}")

# ---------------------------------------------------------------- 15. сэмплы, лупы, стемы, графики
step("One-shot сэмплы, лупы, стемы (mp3 320), графики...")
SAMPLES = []


def cut_save(y, sr, a, b, path, fade_ms=8):
    seg = y[..., max(0, int(a * sr)):int(b * sr)].copy()
    if seg.shape[-1] < 64:
        return False
    n = int(fade_ms / 1000 * sr)
    if seg.shape[-1] > 2 * n:
        seg[..., -n:] *= np.linspace(1, 0, n)
        seg[..., :32] *= np.linspace(0, 1, 32)
    pk = np.abs(seg).max()
    if pk > 0:
        seg = seg / pk * 10 ** (-1 / 20)
    sf.write(path, seg.T if seg.ndim > 1 else seg, sr)
    SAMPLES.append(os.path.relpath(path, OUT))
    return True


with Guard("one-shots"):
    maxlen = {"kick": 1.2, "snare": 1.0, "hh": 0.6, "toms": 1.0, "ride": 2.0, "crash": 3.0}
    gap = {"kick": 0.25, "snare": 0.25, "hh": 0.09, "toms": 0.25, "ride": 0.3, "crash": 0.6}
    for p in PARTS:
        key = f"drums_{p}"
        if key not in DRUM_STEMS or not HITS[p]:
            continue
        y, sr0 = load(DRUM_STEMS[key], mono=False)
        ts = [h["t"] for h in HITS[p]]
        cands = []
        for i, h in enumerate(HITS[p]):
            nxt = ts[i + 1] if i + 1 < len(ts) else DUR
            prv = ts[i - 1] if i > 0 else -10
            if nxt - h["t"] >= gap[p] and h["t"] - prv >= 0.05:
                cands.append((h["vel"], h["t"], nxt))
        cands.sort(reverse=True)
        for j, (v, t, nxt) in enumerate(cands[:3]):
            cut_save(y, sr0, t - 0.005, min(nxt - 0.005, t + maxlen[p]), f"{OUT}/samples/{p}_{j + 1}.wav")
    if "bass" in STEMS:
        bnotes = pitched_notes("bass", 64)
        if len(bnotes):
            y, sr0 = load(STEMS["bass"], mono=False)
            starts = bnotes[:, 0]
            best = None
            for on, off, pch, v in bnotes:
                nxt = starts[starts > on + 0.01]
                end = min(off + 0.3, on + 3.0, (nxt[0] - 0.005) if len(nxt) else DUR)
                score = (end - on) * v
                if best is None or score > best[0]:
                    best = (score, on, end, pch)
            if best:
                cut_save(y, sr0, best[1] - 0.005, best[2], f"{OUT}/samples/808_{midi_name(best[3])}.wav", fade_ms=30)
with Guard("лупы"):
    Lb = (REPORT.get("harmony", {}).get("main_loop") or {}).get("bars") or 4
    Lb = max(4, int(Lb))
    hook = max(SECTIONS, key=lambda s: s["energy_1_10"]) if SECTIONS else {"bar_start": 1}
    k0 = hook["bar_start"] - 1
    a, b = GRID.bar_start(k0), GRID.bar_start(k0 + Lb)
    if b <= DUR + 0.01:
        cut_save(MIX_ST, SR, a, b, f"{OUT}/loops/full_mix_{Lb}bars_{BPM}bpm.wav", fade_ms=3)
        if os.path.exists(HARM_PATH):
            yh_st, _ = load(HARM_PATH, mono=False)
            cut_save(yh_st, SR, a, b, f"{OUT}/loops/melody_no_drums_{Lb}bars_{BPM}bpm.wav", fade_ms=3)
        if "drums" in STEMS:
            yd, _ = load(STEMS["drums"], mono=False)
            cut_save(yd, SR, a, GRID.bar_start(k0 + 2), f"{OUT}/loops/drums_2bars_{BPM}bpm.wav", fade_ms=3)
with Guard("стемы mp3"):
    for name, p in list(STEMS.items()) + [(f"drums_{k}", v) for k, v in DRUM_STEMS.items()]:
        if name in ACTIVE:
            subprocess.run(f"ffmpeg -y -i {shlex.quote(p)} -b:a 320k {shlex.quote(f'{OUT}/stems/{name}.mp3')} -loglevel error",
                           shell=True)
PLOTS = []
with Guard("графики"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa.display
    colors = {"Интро": "#6c757d", "Куплет": "#2b8a3e", "Хук/Припев": "#e8590c", "Брейк/Бридж": "#1971c2", "Аутро": "#495057"}
    fig, ax = plt.subplots(4, 1, figsize=(18, 13), gridspec_kw={"height_ratios": [2, 1, 2, 1]})
    tt = np.arange(len(y22)) / 22050
    ax[0].plot(tt[::20], y22[::20], lw=0.3, color="#222")
    for s in SECTIONS:
        ax[0].axvspan(s["time_start"], s["time_end"], alpha=0.25, color=colors.get(s["label"], "#999"))
        ax[0].text(s["time_start"] + 0.3, 0.9 * np.abs(y22).max(), f"{s['label']} {s['letter']}\n{s['bars']} т.", fontsize=8)
    ax[0].set_title(f"{TRACK_NAME} — {BPM} BPM, {KEY['name'] if KEY else '?'}, {BPB}/4 — структура")
    ax[0].set_xlim(0, DUR)
    if "structure" in REPORT:
        ax[1].bar(np.arange(1, GRID.nbars + 1), np.array(REPORT["structure"]["bar_rms_db"]) + 60, color="#555")
        ax[1].set_title("Громкость по тактам (dB + 60)")
        ax[1].set_xlim(0.5, GRID.nbars + 0.5)
    if BAR_ACT:
        Aimg = np.array([BAR_ACT[s] for s in BAR_ACT])
        ax[2].imshow(np.clip(Aimg, -60, 0), aspect="auto", cmap="magma", extent=[0.5, GRID.nbars + 0.5, len(BAR_ACT) - 0.5, -0.5])
        ax[2].set_yticks(range(len(BAR_ACT)))
        ax[2].set_yticklabels(list(BAR_ACT))
        ax[2].set_title("Что звучит в каждом такте (стемы, dB)")
    ax[3].plot(np.arange(1, len(bar_bpm) + 1), bar_bpm, color="#c92a2a")
    ax[3].set_title("Темп по тактам")
    ax[3].set_xlabel("такт")
    plt.tight_layout()
    plt.savefig(f"{OUT}/plots/01_overview.png", dpi=110)
    plt.close()
    fig = plt.figure(figsize=(18, 6))
    Smel = librosa.power_to_db(librosa.feature.melspectrogram(y=y22, sr=22050, n_mels=128), ref=np.max)
    librosa.display.specshow(Smel, sr=22050, x_axis="time", y_axis="mel", cmap="magma")
    plt.colorbar(format="%+2.0f dB")
    plt.title("Мел-спектрограмма")
    plt.tight_layout()
    plt.savefig(f"{OUT}/plots/02_spectrogram.png", dpi=100)
    plt.close()
    if "eq_curve_third_octave_db" in MIXA:
        fs_ = [float(k[:-2]) for k in MIXA["eq_curve_third_octave_db"]]
        vs = list(MIXA["eq_curve_third_octave_db"].values())
        fig = plt.figure(figsize=(12, 5))
        plt.semilogx(fs_, vs, marker="o", label="трек")
        ref = np.array(vs)[np.argmin(np.abs(np.array(fs_) - 1000))]
        plt.semilogx(fs_, ref - 3 * np.log2(np.array(fs_) / 1000), "--", label="розовый шум (-3 dB/окт)")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.title("Средняя АЧХ (1/3 октавы) — для подгонки EQ под референс")
        plt.xlabel("Гц")
        plt.ylabel("dB")
        plt.tight_layout()
        plt.savefig(f"{OUT}/plots/03_eq_curve.png", dpi=100)
        plt.close()
    if DRUMS.get("main_patterns_1bar"):
        pat = DRUMS["main_patterns_1bar"][0]
        k = pat["bars"][0] - 1
        parts = [p for p in PARTS if HITS[p]]
        img = np.zeros((len(parts), STEPS))
        for i, p in enumerate(parts):
            for s_, hs in GRIDS[p].get(k, {}).items():
                img[i, s_] = max(h["vel"] for h in hs)
        fig = plt.figure(figsize=(12, 0.8 * len(parts) + 1.5))
        plt.imshow(img, aspect="auto", cmap="Oranges", vmin=0, vmax=127)
        plt.yticks(range(len(parts)), [PART_RU[p] for p in parts])
        plt.xticks(range(STEPS), [str(i + 1) for i in range(STEPS)])
        for x in range(0, STEPS + 1, 4):
            plt.axvline(x - 0.5, color="k", lw=1.5)
        plt.title(f"Главный паттерн барабанов (такт {k + 1}, повторов {pat['count']}), 1/16, цвет = velocity")
        plt.tight_layout()
        plt.savefig(f"{OUT}/plots/04_drum_pattern.png", dpi=110)
        plt.close()
    if CHORDS:
        fig = plt.figure(figsize=(18, 4))
        chs = librosa.feature.chroma_cqt(y=load(HARM_PATH, sr=22050)[0], sr=22050, hop_length=2048)
        librosa.display.specshow(chs, sr=22050, hop_length=2048, x_axis="time", y_axis="chroma", cmap="Greys")
        for a_, b_, l_ in CHORDS:
            if b_ - a_ > 0.4 and l_ not in ("N", "X"):
                plt.text(a_, 11.6, chord_name(l_), fontsize=7, color="#c92a2a", rotation=90, va="top")
        plt.title("Хромаграмма и аккорды")
        plt.tight_layout()
        plt.savefig(f"{OUT}/plots/05_harmony.png", dpi=100)
        plt.close()
    for s_name, fname in (("bass", "06_pianoroll_bass.png"), (next(iter(MELODY), None), "07_pianoroll_melody.png")):
        if not s_name:
            continue
        n = pitched_notes(s_name, 64 if s_name == "bass" else 127)
        if not len(n):
            continue
        lim = GRID.bar_start(min(GRID.nbars, 16))
        n = n[n[:, 0] < lim]
        if not len(n):
            continue
        fig = plt.figure(figsize=(18, 5))
        for on, off, p, v in n:
            plt.barh(p, off - on, left=on, height=0.8, color=plt.cm.viridis(v / 127))
        for k in range(min(GRID.nbars, 16) + 1):
            plt.axvline(GRID.bar_start(k), color="#aaa", lw=0.6)
        yt = range(int(n[:, 2].min()), int(n[:, 2].max()) + 1)
        plt.yticks(list(yt), [midi_name(m) for m in yt], fontsize=7)
        plt.title(f"Пиано-ролл: {s_name} (первые 16 тактов, линии = такты)")
        plt.tight_layout()
        plt.savefig(f"{OUT}/plots/{fname}", dpi=100)
        plt.close()
PLOTS = sorted(os.listdir(f"{OUT}/plots"))
print(f"   ✓ сэмплов: {len(SAMPLES)}, графиков: {len(PLOTS)}, стемов: {len(os.listdir(f'{OUT}/stems'))}")

# ---------------------------------------------------------------- 16. отчёт, архив, загрузка
step("Отчёт, архив и загрузка на tempshare...")
L = []


def add(s=""):
    L.append(s)


def fmt_top(lst, n=5):
    return ", ".join(f"{a} ({b}%)" for a, b in (lst or [])[:n]) or "—"


add("=" * 72)
add(f"  BEAT DNA — полный разбор: {TRACK_NAME}")
add("=" * 72)
add(f"Длительность: {DUR:.1f} с ({int(DUR // 60)}:{int(DUR % 60):02d}), тактов: {GRID.nbars}")
add("")
add("1. ПАСПОРТ ТРЕКА")
add("-" * 72)
add(f"BPM: {BPM} (точно {BPM_RAW:.2f})" + (f"  |  в half/double-time ощущается как {alt_bpm}" if alt_bpm else ""))
add(f"Размер: {BPB}/4; темп {'стабильный (сетка/DAW)' if tempo_std < 2 else 'плавает (живое исполнение)'} (±{tempo_std:.1f} BPM)")
if KEY:
    add(f"Тональность: {KEY['name']} = {KEY['full_name']}  |  Camelot {KEY['camelot']}  |  параллельная: {KEY['relative']}")
    add(f"   уверенность {KEY['confidence']}; голоса: хрома={KEY['votes']['chroma']}, аккорды={KEY['votes']['chords']}, "
        f"MIDI={KEY['votes']['midi']}" + (f", Essentia={KEY.get('essentia_votes')}" if KEY.get("essentia_votes") else ""))
    add(f"   альтернативы: {', '.join(a for a, _ in KEY['alternatives'])}")
    add(f"Ноты гаммы: {' '.join(KEY['scale_notes'])}")
    add("Лад (по реально звучащим нотам): " + "; ".join(f"{m['mode']} [{' '.join(m['notes'])}]" for m in KEY["mode_candidates"]))
add(f"Строй: A4 = {REPORT['tuning']['a4_hz']} Гц ({TUNING_CENTS:+.0f} центов от 440)"
    + ("  ⚠️ трек не в 440! Подстрой сэмплы/синты на эту величину" if abs(TUNING_CENTS) > 12 else ""))
if MIXA:
    add(f"Громкость: {MIXA.get('integrated_lufs')} LUFS, true peak {MIXA.get('true_peak_dbtp')} dBTP")
add("")
add("2. ЖАНР, ВАЙБ, ИНСТРУМЕНТЫ (AI)")
add("-" * 72)
add(f"Жанр (CLAP): {fmt_top(TAGS.get('genre'), 6)}")
add(f"Настроение: {fmt_top(TAGS.get('mood'), 5)}")
add(f"Инструменты в миксе: {fmt_top(TAGS.get('instruments'), 8)}")
add(f"Продакшн: {fmt_top(TAGS.get('production'), 5)}")
if TAGS.get("drum_kit_style"):
    add(f"Стиль драм-кита: {fmt_top(TAGS['drum_kit_style'], 3)}")
for s, v in (TAGS.get("instrument_per_stem") or {}).items():
    add(f"   стем {s}: {fmt_top(v, 4)}")
ess = TAGS.get("essentia") or {}
if ess.get("genre_discogs400"):
    add(f"Жанр (Essentia Discogs-400): {fmt_top(ess['genre_discogs400'], 6)}")
if ess.get("mood_theme"):
    add(f"Тема/настроение (Essentia): {fmt_top(ess['mood_theme'], 6)}")
if ess.get("instruments"):
    add(f"Инструменты (Essentia): {fmt_top(ess['instruments'], 6)}")
for k in ("danceability", "voice_instrumental", "mood_aggressive", "mood_sad", "mood_party", "mood_relaxed"):
    if ess.get(k):
        add(f"   {k}: {fmt_top(ess[k], 2)}")
add("")
add("3. СТРУКТУРА / АРАНЖИРОВКА")
add("-" * 72)
for s in SECTIONS:
    add(f"{s['label']:<12} [{s['letter']}] такты {s['bar_start']:>3}-{s['bar_end']:<3} ({s['bars']:>2} т.)  "
        f"{s['time_start']:>6.1f}-{s['time_end']:<6.1f} с  энергия {s['energy_1_10']:>2}/10  "
        f"звучит: {', '.join(s['active_stems']) or '—'}" + ("  | стоп барабанов перед секцией" if s["drum_stop_before"] else ""))
add("")
add("4. ГАРМОНИЯ")
add("-" * 72)
ml = REPORT.get("harmony", {}).get("main_loop")
if ml:
    add(f"Главный луп аккордов ({ml['bars']} такт., покрывает {ml['coverage_pct']}% трека):")
    add("   " + " | ".join(ml["chords"]))
    add("   " + " | ".join(ml["roman"]))
    for c, notes in zip(ml["chords"], ml["notes"]):
        add(f"   {c}: {' '.join(notes)}")
add("Аккорды по тактам:")
for i in range(0, GRID.nbars, 8):
    add(f"   т.{i + 1:>3}: " + " | ".join(BAR_CHORD_NAMES[i:i + 8]))
add("")
add("5. МЕЛОДИЯ")
add("-" * 72)
for s, m in MELODY.items():
    inst = fmt_top((TAGS.get("instrument_per_stem") or {}).get(s), 3)
    add(f"Стем {s}: {m['texture']}; диапазон {m['range']} (центр {m['median_pitch']}); {m['notes_per_bar']} нот/такт; "
        f"длина ноты ~{m['median_note_length_beats']} доли; луп {m['loop_length_bars'] or '?'} такт.")
    add(f"   частые ноты: {', '.join(x['note'] + ' ' + str(x['share_pct']) + '%' for x in m['top_notes'])}")
    add(f"   звук (CLAP): {inst}; dettato: {', '.join(m['dettato_instruments']) or '—'}")
add("")
add("6. БАРАБАНЫ")
add("-" * 72)
add(f"Источник: {DRUM_SOURCE}. Ощущение: {DRUMS.get('feel', '—')}. Уникальных паттернов тактов: {DRUMS.get('unique_bar_patterns', '—')}")
add("Обозначения: X громкий удар, x тихий, o открытый хэт, r ролл (несколько ударов в 1/16), | = доля")
for i, pat in enumerate(DRUMS.get("main_patterns_1bar", [])[:3]):
    add(f"Паттерн #{i + 1} (повторов {pat['count']}, такты {', '.join(map(str, pat['bars'][:12]))}...):")
    for p, row in pat["grid"].items():
        add(f"   {PART_RU[p]:<11}|{row}|")
lp = DRUMS.get("main_loop_2bars")
if lp:
    add(f"Главный 2-тактовый луп (с такта {lp['first_bar']}, повторов {lp['count']}):")
    for p in lp["grid_bar1"]:
        add(f"   {PART_RU[p]:<11}|{lp['grid_bar1'][p]}||{lp['grid_bar2'].get(p, '')}|")
if DRUMS.get("hihat_base_rate"):
    add(f"Хэты: базовая сетка {DRUMS['hihat_base_rate']}; интервалы: {DRUMS.get('hihat_intervals')}; открытых: {DRUMS.get('open_hats', 0)}")
hr = DRUMS.get("hihat_rolls")
if hr:
    add(f"Хэт-роллы: {hr['count']} шт. (~{hr['per_8_bars']} на 8 тактов), типы: {hr['types']}")
    for r_ in hr["examples"][:8]:
        add(f"   такт {r_['bar']}, доля {r_['beat']}: {r_['notes']} нот {r_['type']}")
sw = DRUMS.get("swing", {})
if sw:
    add(f"Свинг (по {sw.get('measured_on')}): 1/16 = {sw.get('swing_16th_pct', '—')}%, 1/8 = {sw.get('swing_8th_pct', '—')}%  ({sw.get('hint')})")
hm = DRUMS.get("humanize")
if hm:
    add(f"Гуманизация: {hm['verdict']} (разброс ±{hm['std_ms']} мс, среднее смещение {hm['mean_offset_ms']:+} мс)")
if DRUMS.get("hihat_velocity_by_step"):
    add(f"Velocity хэтов по шагам 1/16: {DRUMS['hihat_velocity_by_step']}")
for p, v in (DRUMS.get("parts") or {}).items():
    add(f"   {PART_RU[p]:<11} ударов {v['hits']} ({v['hits_per_bar']}/такт), velocity {v['velocity_mean']}±{v['velocity_std']}, "
        f"хвост ~{v['decay_ms_median']} мс")
ks = DRUMS.get("kick_sound")
if ks:
    add(f"Кик: основной тон {ks['fundamental_hz']} Гц ({ks['note']}), {ks['character']}"
        + (f"; тип: {fmt_top(TAGS.get('kick_type'), 2)}" if TAGS.get("kick_type") else ""))
if TAGS.get("snare_type"):
    add(f"Снейр/клэп: {fmt_top(TAGS['snare_type'], 3)}; яркость ~{DRUMS.get('snare_sound', {}).get('centroid_hz', '—')} Гц")
if DRUMS.get("hh_sound"):
    add(f"Хэты: яркость ~{DRUMS['hh_sound'].get('centroid_hz')} Гц")
add("")
add("7. 808 / БАС")
add("-" * 72)
if BASS:
    add(f"Тип: {BASS.get('type_guess', '—')}; {BASS.get('length_character', '—')} (медиана {BASS.get('median_length_beats', '—')} доли)")
    add(f"Диапазон: {BASS.get('range', '—')}; {BASS.get('octave_hint', '')}; нот/такт {BASS.get('notes_per_bar', '—')}")
    add("Частые ноты: " + ", ".join(f"{x['note']} ({x['degree']}) {x['share_pct']}%" for x in BASS.get("top_notes", [])))
    add(f"Первые ноты: {' '.join(BASS.get('first_32_notes', []))}")
    g = BASS.get("glides")
    if g:
        add(f"Глайды/слайды: {g['count']} (~{g['per_8_bars']} на 8 тактов), частые интервалы (полутоны, кол-во): {g['typical_interval']}")
        for x in g["examples"][:8]:
            add(f"   такт {x['bar']}: {x['from']} → {x['to']} ({x['semitones']:+} пт, {x['duration_ms']} мс)")
    add(f"Саб: пик {BASS.get('sub_peak_hz', '—')} Гц; {BASS.get('distortion', '—')} (гармоники/саб = {BASS.get('harmonics_to_sub_ratio', '—')})")
    if "tuning_offset_cents" in BASS:
        add(f"Подстройка 808: {BASS['tuning_offset_cents']:+} центов от ровных нот")
    if "bass_on_kick_pct" in BASS:
        add(f"С киком: {BASS['kick_relation']} ({BASS['bass_on_kick_pct']}% нот баса на кике, {BASS['kicks_with_bass_pct']}% киков с басом)")
    for s, v in (BASS.get("sidechain") or {}).items():
        add(f"Сайдчейн на {s}: {'ДА' if v['detected'] else 'нет'} (провал {v['dip_db']} dB через {v['min_at_ms']} мс, "
            f"восстановление {v['recover_ms']} мс)")
add("")
add("8. СВЕДЕНИЕ / МАСТЕР")
add("-" * 72)
if MIXA:
    add(f"LUFS {MIXA['integrated_lufs']} (макс. short-term {MIXA['short_term_lufs_max']}), LRA {MIXA['loudness_range_lu']} LU")
    add(f"True peak {MIXA['true_peak_dbtp']} dBTP, RMS {MIXA['rms_dbfs']} dBFS, crest {MIXA['crest_factor_db']} dB, PLR {MIXA['plr_db']} dB, "
        f"клиппинг: {MIXA['clipped_samples']} сэмплов")
    add(f"Стерео: корреляция {MIXA['stereo_correlation']}, side/mid {MIXA['side_to_mid_db']} dB; по полосам: "
        f"{MIXA['stereo_width_side_minus_mid_db']}; саб в моно: {'да' if MIXA['sub_is_mono'] else 'НЕТ'}")
    add(f"Частотный баланс, % энергии: {MIXA['spectral_balance_pct']}")
    add(f"Наклон спектра {MIXA['spectral_tilt_db_per_octave']} dB/окт → {MIXA['brightness']} (розовый шум = -3)")
    if MIXA.get("stem_loudness_relative_to_mix_lu"):
        add(f"Громкость стемов относительно микса (LU): {MIXA['stem_loudness_relative_to_mix_lu']}")
add("")
add("9. РЕЦЕПТ: КАК СДЕЛАТЬ ПОХОЖИЙ БИТ")
add("-" * 72)
n_ = 1
add(f"{n_}) Проект: {BPM} BPM, {BPB}/4" + (f", тональность {KEY['name']} ({' '.join(KEY['scale_notes'])})" if KEY else "")
    + (f", подстрой всё на {TUNING_CENTS:+.0f} центов" if abs(TUNING_CENTS) > 12 else "") + ".")
n_ += 1
if ml:
    add(f"{n_}) Аккорды: луп {ml['bars']} такт. {' | '.join(ml['chords'])} ({' '.join(ml['roman'])}). "
        f"Кинь midi/chords_progression_grid_{BPM}bpm.mid.")
    n_ += 1
if MELODY:
    s, m = next(iter(MELODY.items()))
    inst = (TAGS.get("instrument_per_stem") or {}).get(s) or TAGS.get("instruments") or [["?", 0]]
    add(f"{n_}) Мелодия: звук типа «{inst[0][0]}», {m['texture']}, диапазон {m['range']}, луп {m['loop_length_bars'] or 4} такт. "
        f"MIDI: midi/dettato_{s}_grid_{BPM}bpm.mid (подчисти лишние ноты).")
    n_ += 1
if DRUMS.get("main_patterns_1bar"):
    add(f"{n_}) Барабаны: {DRUMS.get('feel', '')}; хэты {DRUMS.get('hihat_base_rate', '1/8')}"
        + (f" + роллы {', '.join(DRUMS['hihat_rolls']['types'])}" if DRUMS.get("hihat_rolls", {}).get("count") else "")
        + (f"; свинг ~{sw.get('swing_16th_pct')}%" if sw.get("swing_16th_pct") else "")
        + f". Паттерн — в разделе 6, MIDI: midi/drum_loop_main_2bars.mid и drums_from_stems_grid_{BPM}bpm.mid, звуки — samples/.")
    n_ += 1
if BASS:
    add(f"{n_}) 808/бас: {BASS.get('type_guess', '')}, {BASS.get('length_character', '')}, {BASS.get('distortion', '')}"
        + (f", глайды ~{BASS['glides']['per_8_bars']} на 8 тактов" if BASS.get("glides") else "")
        + (f"; {BASS['kick_relation']}" if BASS.get("kick_relation") else "")
        + f". MIDI: midi/dettato_bass_grid_{BPM}bpm.mid, звук: samples/808_*.wav.")
    n_ += 1
if SECTIONS:
    add(f"{n_}) Аранжировка: " + " → ".join(f"{s['label']} {s['bars']}т" for s in SECTIONS) + ".")
    n_ += 1
if MIXA:
    add(f"{n_}) Сведение: цель ~{MIXA['integrated_lufs']} LUFS, пик ≤ {max(-1.0, MIXA['true_peak_dbtp']):.1f} dBTP, "
        f"саб {'в моно' if MIXA['sub_is_mono'] else 'с шириной'}, тембр {MIXA['brightness']}; "
        f"сравни АЧХ с plots/03_eq_curve.png / eq_curve_third_octave.csv.")
    n_ += 1
add(f"{n_}) Всё сразу: midi/ALL_IN_ONE_grid_{BPM}bpm.mid — аккорды, бас, мелодии и барабаны на сетке {BPM} BPM.")
add("")
add("10. ФАЙЛЫ В АРХИВЕ")
add("-" * 72)
add("analysis.json — все цифры (доли, такты, аккорды по времени, удары, ноты, LUFS ...)")
add("midi/: " + ", ".join(sorted(MIDI_FILES)))
add("   *_original_timing.mid — точный тайминг записи; *_grid_*bpm.mid — выровнено и квантайзнуто под сетку BPM (такт 1 = 0)")
add("samples/: " + ", ".join(sorted(os.path.basename(s) for s in SAMPLES if s.startswith("samples"))))
add("loops/: " + ", ".join(sorted(os.listdir(f"{OUT}/loops"))))
add("stems/: " + ", ".join(sorted(os.listdir(f"{OUT}/stems"))))
add("plots/: " + ", ".join(PLOTS))
add("")
add("Модели: BS-Roformer-SW (стемы), MDX23C DrumSep (барабаны), Beat This! (доли/такты), lv-chordia (аккорды), "
    "dettato (audio→MIDI), LAION CLAP music (теги), Essentia Discogs-EffNet (жанр/настроение), librosa/pyloudnorm (DSP).")
if ERRORS:
    add("")
    add("Шаги с ошибками (остальное посчитано):")
    for e in ERRORS:
        add("   - " + e)
REPORT["errors"] = ERRORS
REPORT["files"] = {"midi": MIDI_FILES, "samples": SAMPLES, "plots": PLOTS}

text = "\n".join(L)
with open(f"{OUT}/REPORT_RU.txt", "w", encoding="utf-8") as fh:
    fh.write(text)


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


with open(f"{OUT}/analysis.json", "w", encoding="utf-8") as fh:
    json.dump(REPORT, fh, ensure_ascii=False, indent=1, default=_json_default)
print()
print(text)

archive_full = f"beat_dna_{TRACK_NAME}.zip"
archive_light = f"beat_dna_{TRACK_NAME}_light.zip"
with zipfile.ZipFile(archive_full, "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{OUT}/**/*", recursive=True):
        if os.path.isfile(p):
            z.write(p, os.path.relpath(p, OUT))
with zipfile.ZipFile(archive_light, "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{OUT}/**/*", recursive=True):
        if os.path.isfile(p) and not os.path.relpath(p, OUT).startswith("stems"):
            z.write(p, os.path.relpath(p, OUT))
print(f"\n   ✓ Полный архив: {archive_full} ({os.path.getsize(archive_full) // 1024 // 1024} MB), "
      f"лёгкий (без стемов): {archive_light} ({os.path.getsize(archive_light) // 1024} KB)")


def upload(path):
    r = subprocess.run(f'curl -s -X POST -F "file=@{path}" -F "duration={TEMPSHARE_DURATION}" https://tmps.site/upload',
                       shell=True, capture_output=True, text=True)
    try:
        data = json.loads(r.stdout)
        if data.get("success"):
            return data
    except Exception:
        pass
    print(f"   ⚠️ tempshare не принял {path}: {r.stdout[:300]}")
    return None


links = {}
for label, path in (("ПОЛНЫЙ (со стемами)", archive_full), ("ЛЁГКИЙ (отчёт+MIDI+сэмплы)", archive_light)):
    d = upload(path)
    if d:
        links[label] = d
print("\n" + "=" * 64)
print("  ✓ ГОТОВО")
print("=" * 64)
if links:
    for label, d in links.items():
        print(f"  {label}")
        print(f"    Страница:  {d['url']}")
        print(f"    Прямая:    {d['raw_url']}")
        print(f"    Действует: {TEMPSHARE_DURATION} дней (до {d.get('expires', '?')})")
else:
    print(f"  Загрузка не удалась — файлы лежат локально: {os.path.abspath(archive_full)}")
print("=" * 64)
