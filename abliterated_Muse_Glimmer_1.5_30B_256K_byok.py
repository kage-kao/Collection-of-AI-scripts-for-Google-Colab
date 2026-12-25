#!/usr/bin/env python3
"""Muse Glimmer 1.5 30B abliterated (CHiPS IQ3_XXS) + DFlash-2 on llama.cpp for a Colab T4, served through a Cloudflare quick tunnel."""
import argparse
import hashlib
import json
import os
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path

WORK = Path("/content/muse" if Path("/content").is_dir() else "muse").resolve()
NAME = "muse-glimmer-1.5-30b"
EFFORTS = ("low", "medium", "high", "xhigh")  # the chat template rejects any other level

LLAMA_TAG = "b13604"
LLAMA_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
# CUDA 12.8, not 13.5: a T4 gets only PTX from these builds, and newer PTX needs a newer driver
LLAMA_ARCHIVES = {
    f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz":
        "b77186bc392700b68f9311bb98b4b8ae6fdd4d204137d0604b86e8c51fd3b33f",
    f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz":
        "94bf11288e492c9150e781fda0fdda5f7f2ce565dd8fb1d6da6c86c8244ecee5",
}
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/download/2026.12.2/cloudflared-linux-amd64"
CLOUDFLARED_SHA256 = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"

MODEL = {
    "repo_id": "Kujirachan/Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-GGUF",
    "revision": "9e3e604a7b647394e010210f46a21a3c8cc1be33",
    "filename": "Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_XXS.gguf",
    "sha256": "961ce9e42b80121d9f0889cfbec3fb326eeb12f9aedbcbc0e4e938cad37d6738",
}
DRAFTER = {
    "repo_id": "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
    "revision": "910b6e20c9764098ef08b708df2e2be98a3c8394",
    "filename": "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf",
    "sha256": "0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745",
}

RUNNING = {}
FAILURES = (OSError, HTTPException, ValueError, KeyError)


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def die(message):
    raise SystemExit(f"\nОШИБКА: {message}")


def tail(path, lines=30):
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def http(url, payload=None, key=None, headers=None, timeout=900):
    headers = {"User-Agent": "muse-colab", "Content-Type": "application/json", **(headers or {})}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None if payload is None else json.dumps(payload).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=timeout) as response:
        return json.load(response)


def verified(path, digest):
    """Hash once and remember it, so a rerun starts in seconds."""
    if not path.is_file():
        return False
    mark = path.with_name(path.name + ".ok")
    stat = path.stat()
    stamp = f"{digest} {stat.st_size} {stat.st_mtime_ns}"
    if mark.is_file() and mark.read_text() == stamp:
        return True
    log(f"Проверяю SHA256 {path.name}")
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            return False
    mark.write_text(stamp)
    return True


def download(url, path, digest):
    if not verified(path, digest):
        log(f"Скачиваю {path.name}")
        subprocess.run(["curl", "-fL", "--retry", "5", "--progress-bar", "-o", path, url], check=True)
        if not verified(path, digest):
            path.unlink()
            die(f"SHA256 не совпал у {path.name}, запустите ещё раз")
    return path


def hf_download(repo_id, revision, filename, sha256):
    path = WORK / "models" / filename
    if not verified(path, sha256):
        from huggingface_hub import hf_hub_download  # preinstalled in Colab

        log(f"Скачиваю {filename} из {repo_id}")
        hf_hub_download(repo_id, filename, revision=revision, local_dir=path.parent, force_download=path.is_file())
        if not verified(path, sha256):
            path.unlink()
            die(f"SHA256 не совпал у {filename}, запустите ещё раз")
    return path


def start(name, command, env=None):
    with (WORK / f"{name}.log").open("ab") as out:
        RUNNING[name] = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, env=env)
    (WORK / "pids.json").write_text(json.dumps({n: p.pid for n, p in RUNNING.items()}))
    return RUNNING[name]


def stop(name):
    process = RUNNING.get(name)
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def stop_leftovers():
    """Kill what an earlier run of this script left behind: it would still hold the VRAM."""
    record = WORK / "pids.json"
    if not record.is_file():
        return
    for name, pid in json.loads(record.read_text()).items():
        try:
            if name.encode() in Path(f"/proc/{pid}/cmdline").read_bytes():
                os.kill(pid, signal.SIGKILL)
                log(f"Остановил {name} от прошлого запуска")
                time.sleep(3)
        except OSError:
            pass


def gpu():
    query = ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(query, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        die("нет GPU. Colab: «Среда выполнения» → «Сменить среду выполнения» → T4 GPU")
    name, total, used = (part.strip() for part in out.splitlines()[0].split(","))
    return name, int(total), int(used)


def install_llama():
    root = WORK / f"llama-{LLAMA_TAG}"
    if not (root / ".ready").is_file():
        root.mkdir(exist_ok=True)
        for name, digest in LLAMA_ARCHIVES.items():
            archive = download(LLAMA_URL + name, WORK / name, digest)
            subprocess.run(["tar", "-xzf", archive, "--strip-components=1", "-C", root], check=True)
            archive.unlink()
        (root / ".ready").touch()
    return root


def server_command(binary, model, drafter, port, ctx, draft, extra):
    command = [
        binary, "-m", model, "-a", NAME, "--jinja", "--no-mmproj", "--no-ui",
        "-ngl", "99", "-fa", "on", "-c", str(ctx), "-ctk", "q8_0", "-ctv", "q8_0",
        # a second slot keeps side requests (titles, subagents) from queueing past Cloudflare's timeout
        "-np", "2", "--kv-unified", "--cache-ram", "4096", "--ctx-checkpoints", "16",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "64", "--min-p", "0",
        "--host", "127.0.0.1", "--port", str(port),
    ]
    if draft != "off":
        command += ["-md", drafter, "--spec-type", "draft-dflash", "--spec-draft-n-max", "15",
                    "-ngld", "99" if draft == "gpu" else "0"]
    return command + extra


def healthy(process, base, timeout=1800):
    began = shown = time.monotonic()
    while process.poll() is None and time.monotonic() - began < timeout:
        try:
            http(base + "/health", timeout=5)
            return True
        except FAILURES:
            pass
        if time.monotonic() - shown >= 30:
            shown = time.monotonic()
            log(f"Модель загружается, {int(shown - began)} с")
        time.sleep(2)
    return False


def ask(base, key, prompt, effort, max_tokens, tools=None):
    body = {"model": NAME, "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": effort, "max_tokens": max_tokens}
    if tools:
        body["tools"] = tools
    return http(base + "/v1/chat/completions", body, key)


def self_test(base, key, draft):
    log("Самотест: прогрев (в первый раз драйвер компилирует ядра под T4, это может занять несколько минут)")
    ask(base, key, "Say OK.", "low", 32)

    log("Самотест: код на xhigh")
    prompt = "Write a Python function that converts ISO 8601 durations such as P1DT2H30M to seconds, with asserts."
    timings = ask(base, key, prompt, "xhigh", 768)["timings"]
    log(f"  генерация {timings['predicted_per_second']:.1f} ток/с")
    if draft != "off":
        drafted = timings.get("draft_n", 0)
        if drafted:
            accepted = timings["draft_n_accepted"]
            log(f"  acceptance драфтера {accepted / drafted:.0%} ({accepted}/{drafted})")
            if accepted / drafted < 0.1:
                log("  это мало: перезапустите с --draft off и сравните ток/с")
        else:
            log("  драфтер не участвовал, смотрите llama-server.log")

    log("Самотест: вызов инструмента на xhigh")
    read_file = {"type": "function", "function": {
        "name": "read_file", "description": "Read a file from the project",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
    message = ask(base, key, "What is in config.json?", "xhigh", 2048, [read_file])["choices"][0]["message"]
    called = [call["function"]["name"] for call in message.get("tool_calls") or []]
    log("  вызовы инструментов работают" if "read_file" in called else "  инструмент НЕ вызван, смотрите llama-server.log")


def launch(command, env, base, key, draft):
    log("Запускаю llama-server " + ("без драфтера" if draft == "off" else f"с DFlash-2 на {draft.upper()}"))
    process = start("llama-server", command, env)
    if healthy(process, base):
        try:
            self_test(base, key, draft)
        except FAILURES as error:
            log(f"Самотест упал: {error}")
            time.sleep(3)
            # without the drafter there is nothing left to drop: keep a live server
            if draft == "off" and process.poll() is None:
                return True
        else:
            if process.poll() is None:
                return True
    stop("llama-server")
    log("Конец лога llama-server:\n" + tail(WORK / "llama-server.log"))
    return False


def open_tunnel(cloudflared, port):
    log_path = WORK / "cloudflared.log"
    log_path.write_bytes(b"")
    command = [cloudflared, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"]
    process = start("cloudflared", command)
    deadline = time.monotonic() + 90
    while process.poll() is None and time.monotonic() < deadline:
        found = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", log_path.read_text(errors="replace"))
        if found:
            return found.group()
        time.sleep(1)
    die("Cloudflare не выдал адрес:\n" + tail(log_path))


def reachable(url, key, timeout=180):
    host = url.removeprefix("https://")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            # ask over DoH first: an early system lookup would cache "no such host" for minutes
            dns = http(f"https://1.1.1.1/dns-query?name={host}&type=A",
                       headers={"Accept": "application/dns-json"}, timeout=10)
            if dns.get("Answer"):
                http(url + "/v1/models", key=key, timeout=20)
                return True
        except FAILURES:
            pass
        time.sleep(3)
    return False


def show_byok(url, key, ctx):
    base = url + "/v1"
    model = {
        "name": "Muse Glimmer 1.5 30B abliterated",
        "tool_call": True,
        "interleaved": {"field": "reasoning_content"},
        "limit": {"context": ctx, "output": min(32768, ctx // 4)},
        "variants": {effort: {"reasoningEffort": effort} for effort in EFFORTS},
    }
    config = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"colab/{NAME}",
        "provider": {"colab": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Colab llama.cpp",
            "options": {"baseURL": base, "apiKey": key},
            "models": {NAME: model},
        }},
    }
    text = json.dumps(config, indent=2)
    (WORK / "opencode.json").write_text(text)
    body = json.dumps({"model": NAME, "reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "Hi"}]})
    print(f"""
==================== BYOK (OpenAI-compatible) ====================
Base URL : {base}
API Key  : {key}
Model    : {NAME}
Context  : {ctx}

==================== opencode.json (OpenCode V1 и V2) ============
{text}

==================== проверка ====================================
curl {base}/chat/completions -H "Authorization: Bearer {key}" -H "Content-Type: application/json" -d {shlex.quote(body)}
==================================================================
""", flush=True)


def relay(log_path, position):
    """Print the speed and acceptance lines the server logged since the last call."""
    with log_path.open("rb") as file:
        file.seek(position)
        data = file.read()
    complete = data[: data.rfind(b"\n") + 1]
    for line in complete.decode(errors="replace").splitlines():
        if "eval time =" in line or "draft acceptance =" in line:
            print("  " + line.rsplit("|", 1)[-1].strip(), flush=True)
    return position + len(complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", choices=["auto", "gpu", "cpu", "off"], default="auto",
                        help="где держать DFlash-2: auto = на GPU, при сбое без него; cpu = -ngld 0")
    parser.add_argument("--ctx", type=int, default=262144, help="контекст в токенах")
    parser.add_argument("--extra", default="",
                        help='свои флаги llama-server, например --extra="--reasoning-effort high"')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    (WORK / "models").mkdir(parents=True, exist_ok=True)
    stop_leftovers()
    name, total, used = gpu()
    log(f"GPU: {name}, {total} MiB, занято {used} MiB")
    if total < 14000:
        die("нужно около 15 GiB видеопамяти (Tesla T4)")
    if used > 1000:
        log("Часть видеопамяти занята другим процессом; при сбое перезапустите среду выполнения")

    model = hf_download(**MODEL)
    drafter = None if args.draft == "off" else hf_download(**DRAFTER)
    root = install_llama()
    env = {**os.environ, "LD_LIBRARY_PATH": f"{root}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    devices = subprocess.run([root / "llama-server", "--list-devices"], env=env, capture_output=True, text=True)
    if "CUDA0" not in devices.stdout + devices.stderr:
        die("llama.cpp не видит GPU и пошёл бы на CPU:\n" + devices.stdout + devices.stderr)
    cloudflared = download(CLOUDFLARED_URL, WORK / "cloudflared", CLOUDFLARED_SHA256)
    cloudflared.chmod(0o755)

    key_file = WORK / "api_key"
    if not key_file.is_file():
        key_file.touch(mode=0o600)
        key_file.write_text("sk-" + secrets.token_hex(24))
    key = env["LLAMA_API_KEY"] = key_file.read_text().strip()

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    draft = "gpu" if args.draft == "auto" else args.draft
    extra = shlex.split(args.extra)
    server_log = WORK / "llama-server.log"

    def command():
        return server_command(root / "llama-server", model, drafter, port, args.ctx, draft, extra)

    try:
        started = launch(command(), env, base, key, draft)
        if not started and draft != "off":
            log("Снимаю --spec-флаги и запускаю без драфтера")
            draft = "off"
            started = launch(command(), env, base, key, draft)
        if not started:
            die(f"llama-server не запустился, полный лог: {server_log}")
        log(f"VRAM занято: {gpu()[2]} из {total} MiB")

        url = open_tunnel(cloudflared, port)
        if not reachable(url, key):
            log("Не смог проверить адрес изнутри Colab, повторите curl ниже через минуту")
        show_byok(url, key, args.ctx)
        log("Работает, пока выполняется эта ячейка. Остановить: кнопка ■")

        position = server_log.stat().st_size
        restarts = 0
        while True:
            time.sleep(5)
            position = relay(server_log, position)
            server = RUNNING["llama-server"]
            if server.poll() is not None:
                log(f"llama-server упал (код {server.returncode}):\n{tail(server_log)}")
                restarts += 1
                if restarts > 3:
                    die("слишком много перезапусков")
                if draft != "off":
                    log("Перезапускаю без драфтера")
                    draft = "off"
                if not healthy(start("llama-server", command(), env), base):
                    die(f"перезапуск не удался, полный лог: {server_log}")
                log("llama-server снова работает, адрес и ключ прежние")
            if RUNNING["cloudflared"].poll() is not None:
                log("cloudflared остановился, открываю новый туннель: адрес изменится")
                url = open_tunnel(cloudflared, port)
                reachable(url, key)
                show_byok(url, key, args.ctx)
    except KeyboardInterrupt:
        log("Останавливаю")
    finally:
        for process_name in RUNNING:
            stop(process_name)


if __name__ == "__main__":
    main()
