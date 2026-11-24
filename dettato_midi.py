#!/usr/bin/env python3
"""
Colab-скрипт: аудио → MIDI через dettato (kobimusic) + загрузка на tempshare.

Как использовать:
  1. Открой https://colab.research.google.com
  2. Меню Runtime → Change runtime type → T4 GPU (бесплатно)
  3. Вставь всё содержимое этого файла в одну ячейку (или запусти одной командой через curl)
  4. Нажми ▶ (Shift+Enter)
  5. Вставь прямую ссылку на скачивание аудиофайла (или ZIP с треками)
  6. В конце получишь ссылку на архив с MIDI, действующую 7 дней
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

import subprocess, glob, zipfile, re, shutil, shlex, json, time
from urllib.request import Request, urlopen

# ============ НАСТРОЙКИ ============
DETTATO_REPO = "git+https://github.com/kobimusic/dettato"
TEMPSHARE_DURATION = 7  # срок действия ссылки, дней
SAMPLE_RATE = 44100     # модели барабанов нужно >= 40 кГц
AUDIO_EXT = (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".opus", ".aiff", ".aif", ".wma")
# ==================================


def run(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode != 0:
        sys.exit(f"❌ Команда завершилась с ошибкой: {cmd}")
    return r


print("=" * 60)
print("  dettato — аудио → MIDI (инструменты + барабаны)")
print("=" * 60)

# 1. Установка зависимостей
print("\n[1/7] Установка пакетов...")
run(f"pip install -q -U {DETTATO_REPO}")
if shutil.which("ffmpeg") is None:
    run("apt-get -qq update && apt-get -qq install -y ffmpeg > /dev/null")
else:
    print("   ✓ ffmpeg уже установлен")

# 2. Скачивание трека
print("\n[2/7] Скачивание трека...")
try:
    request = Request(TRACK_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=120) as response, open("input_track", "wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
except Exception as error:
    sys.exit(f"❌ Не удалось скачать трек: {error}")

if os.path.getsize("input_track") <= 1000:
    sys.exit("❌ Трек не скачался или файл слишком маленький (проверь, что ссылка прямая)")
print(f"   ✓ Скачано: {os.path.getsize('input_track') // 1024} KB")

# Если это ZIP — распаковываем все аудиофайлы, иначе обрабатываем один трек
if zipfile.is_zipfile("input_track"):
    shutil.rmtree("input_extracted", ignore_errors=True)
    with zipfile.ZipFile("input_track") as z:
        z.extractall("input_extracted")
    audio_files = sorted(
        m for m in glob.glob("input_extracted/**/*", recursive=True)
        if os.path.isfile(m) and m.lower().endswith(AUDIO_EXT)
        and "__MACOSX" not in m and not os.path.basename(m).startswith("._")
    )
else:
    audio_files = ["input_track"]
if not audio_files:
    sys.exit("❌ В архиве нет аудиофайлов")
print(f"   Найдено треков: {len(audio_files)}")

# Имя одиночного трека берём из ссылки
def source_name(path, index):
    if path == "input_track":
        name = os.path.splitext(os.path.basename(parsed_url.path))[0]
        return name or f"track_{index}"
    return os.path.splitext(os.path.basename(path))[0]

# 3. Конвертация всех треков в WAV 44.1kHz стерео
print(f"\n[3/7] Конвертация всех треков в WAV 44.1 кГц...")
shutil.rmtree("input_wav", ignore_errors=True)
os.makedirs("input_wav", exist_ok=True)
input_wavs = []
used_names = set()
for index, source in enumerate(audio_files, 1):
    original_name = source_name(source, index)
    safe_name = re.sub(r"[^A-Za-z0-9А-Яа-я._-]+", "_", original_name).strip("._") or f"track_{index}"
    candidate = safe_name
    suffix = 2
    while candidate.lower() in used_names:
        candidate = f"{safe_name}_{suffix}"
        suffix += 1
    used_names.add(candidate.lower())
    target = os.path.join("input_wav", f"{candidate}.wav")
    print(f"   [{index}/{len(audio_files)}] {os.path.basename(source)} → {os.path.basename(target)}")
    r = run(
        f"ffmpeg -y -i {shlex.quote(source)} -vn -ar {SAMPLE_RATE} -ac 2 "
        f"{shlex.quote(target)} -loglevel error",
        check=False,
    )
    if r.returncode != 0 or not os.path.exists(target):
        print(f"   ⚠️ Не удалось сконвертировать {os.path.basename(source)}, пропускаю")
        continue
    input_wavs.append(target)
if not input_wavs:
    sys.exit("❌ Ни один трек не удалось сконвертировать")

# 4. Загрузка моделей dettato (веса качаются с Hugging Face при первом запуске)
import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n[4/7] Загрузка моделей dettato на {device.upper()}...")
if device == "cpu":
    print("   ⚠️ GPU не найден — будет медленно. Runtime → Change runtime type → T4 GPU")
from dettato import Dettato
try:
    model = Dettato.from_pretrained(device)
except Exception as error:
    sys.exit(f"❌ Не удалось загрузить модели dettato: {error}")
print("   ✓ Модели загружены (транскрайбер, корректор, группировщик, барабаны)")

# 5. Транскрипция всех треков в MIDI
print("\n[5/7] Транскрипция треков в MIDI...")
shutil.rmtree("midi_out", ignore_errors=True)
os.makedirs("midi_out", exist_ok=True)
outputs = []
summaries = []
for index, wav in enumerate(input_wavs, 1):
    name = os.path.splitext(os.path.basename(wav))[0]
    print(f"   [{index}/{len(input_wavs)}] {name}...", flush=True)
    t0 = time.time()
    try:
        res = model.transcribe(wav)
    except Exception as error:
        print(f"   ❌ Ошибка на {name}: {error!r}")
        continue
    mid_path = os.path.join("midi_out", f"{name}.mid")
    json_path = os.path.join("midi_out", f"{name}.json")
    res.save_midi(mid_path)
    with open(json_path, "w") as fh:
        json.dump(res.summary(), fh, indent=1, ensure_ascii=False)
    outputs += [mid_path, json_path]
    summaries.append((name, res, time.time() - t0))
    if device == "cuda":
        torch.cuda.empty_cache()
if not summaries:
    sys.exit("❌ Ни один трек не удалось перевести в MIDI")

# 6. Сводка и упаковка в ZIP
print("\n[6/7] Сводка и упаковка в ZIP...")
for name, res, took in summaries:
    has_drums = any(t.is_drum for t in res.tracks)
    total = sum(len(t.notes) for t in res.tracks)
    print(f"   ✓ {name}: {res.seconds:.0f} с аудио за {took:.0f} с — "
          f"{len(res.tracks)} дорожек, {total} нот, барабаны: {'да' if has_drums else 'нет'}")
    for t in res.tracks:
        print(f"       • {t.name}: {len(t.notes)} нот")
if len(summaries) != len(input_wavs):
    print(f"⚠️ Обработано {len(summaries)} из {len(input_wavs)} треков")

archive_name = "midi.zip"
with zipfile.ZipFile(archive_name, "w", zipfile.ZIP_DEFLATED) as archive:
    for output_file in outputs:
        archive.write(output_file, os.path.basename(output_file))
print(f"   ✓ Архив создан: {archive_name} ({os.path.getsize(archive_name) // 1024} KB)")

# 7. Загрузка архива на tempshare
print("\n[7/7] Загрузка архива на tempshare...")
r = subprocess.run(
    f'curl -s -X POST -F "file=@{archive_name}" -F "duration={TEMPSHARE_DURATION}" '
    f"https://tmps.site/upload",
    shell=True, capture_output=True, text=True,
)
print(r.stdout)

# Парсим ссылку
try:
    data = json.loads(r.stdout)
    if data.get("success"):
        print("\n" + "=" * 60)
        print("  ✓ ГОТОВО")
        print("=" * 60)
        print(f"  Страница:  {data['url']}")
        print(f"  Прямая:    {data['raw_url']}")
        print(f"  Действует: {TEMPSHARE_DURATION} дней (до {data.get('expires','?')})")
        print("=" * 60)
    else:
        print("❌ tempshare вернул ошибку, смотри ответ выше")
except Exception as e:
    print(f"Не удалось распарсить ответ tempshare ({e}), архив лежит локально: {os.path.abspath(archive_name)}")
