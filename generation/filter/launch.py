"""Start the configured service and exec the full filter; not a result monitor."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from .pipeline import HERE, ROOT, api, atomic_json, load_config


def service_command(config):
    s = config['service']
    return [str(Path(s['python']).with_name('vllm')), 'serve', config['model_path'],
            '--served-model-name', config['served_model_name'], '--host', s['host'], '--port', str(s['port']),
            '--dtype', 'bfloat16', '--attention-backend', s['attention_backend'],
            '--max-model-len', str(config['context_length']), '--max-num-seqs', str(config['concurrency']),
            '--max-num-batched-tokens', str(s['max_num_batched_tokens']),
            '--kv-cache-memory-bytes', str(s['kv_cache_memory_bytes']),
            '--enable-prefix-caching', '--mamba-cache-mode', 'align', '--generation-config', 'vllm',
            '--language-model-only', '--reasoning-parser', 'qwen3', '--chat-template', str(HERE / 'chat_template.jinja'),
            '--disable-log-stats', '--disable-uvicorn-access-log', '--uvicorn-log-level', 'warning']


def process_args(pid):
    try:
        return [x.decode() for x in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if x]
    except (OSError, UnicodeDecodeError):
        return []


def active(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1][0] != 'Z'
    except FileNotFoundError:
        return False


def is_vllm_server(args):
    if not args or 'serve' not in args:
        return False
    executable = Path(args[0]).name
    return executable == 'vllm' or (executable.startswith('python') and len(args) > 1 and Path(args[1]).name == 'vllm')


def stop_old_service(config):
    sockets = subprocess.run(['screen', '-ls'], capture_output=True, text=True).stdout
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        args = process_args(proc.name)
        if not is_vllm_server(args) or '--port' not in args:
            continue
        if args[args.index('--port') + 1] != str(config['service']['port']):
            continue
        if config['model_path'] not in args:
            raise RuntimeError('Port is occupied by a different model; not stopping it')
        parent = proc.joinpath('stat').read_text().split(') ', 1)[1].split()[1]
        matches = [line.split()[0] for line in sockets.splitlines()
                   if line.strip().startswith(parent + '.') and
                   any(name in line for name in ['.qwen27b-fp8-score', '.qwen-filter-server'])]
        if len(matches) != 1:
            raise RuntimeError('Existing vLLM is not in a recognized owned screen')
        descendants = {int(proc.name)}
        for _ in range(8):
            previous = set(descendants)
            for child in Path('/proc').iterdir():
                if child.name.isdigit():
                    try:
                        ppid = int(child.joinpath('stat').read_text().split(') ', 1)[1].split()[1])
                        if ppid in descendants:
                            descendants.add(int(child.name))
                    except (OSError, ValueError):
                        pass
            if descendants == previous:
                break
        subprocess.run(['screen', '-S', matches[0], '-X', 'quit'], check=True)
        for _ in range(90):
            if not any(active(pid) for pid in descendants):
                break
            time.sleep(2)
        if any(active(pid) for pid in descendants):
            raise RuntimeError('Previous model has not released its processes')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=HERE / 'config.json')
    args = parser.parse_args(); path = args.config.resolve(); config = load_config(path)
    os.chdir(ROOT)
    py = config['service']['python']
    subprocess.run([py, '-m', 'generation.filter', '--config', str(path), '--prepare-only'], check=True)
    manifest_path = ROOT / config['output_dir'] / 'manifest.json'
    try:
        manifest = json.loads(manifest_path.read_text())
        manifest.update(status='starting', pid=os.getpid())
        atomic_json(manifest_path, manifest)
        stop_old_service(config)
        env_path = str(Path(py).parent) + os.pathsep + os.environ.get('PATH', '')
        subprocess.run(['screen', '-dmS', 'qwen-filter-server', 'env', 'VLLM_LOGGING_LEVEL=WARNING', 'PATH=' + env_path,
                        *service_command(config)], check=True)
        print('FP8 service starting; the full filter starts automatically when ready.', flush=True)
        ready = False
        for _ in range(240):
            try:
                models = api(config, '/v1/models')['data']
                if any(Path(m['root']).resolve() == Path(config['model_path']).resolve() for m in models):
                    ready = True; break
            except Exception:
                pass
            sockets = subprocess.run(['screen', '-ls'], capture_output=True, text=True).stdout
            if '.qwen-filter-server' not in sockets:
                raise RuntimeError('Model service exited during startup')
            time.sleep(5)
        if not ready:
            raise RuntimeError('Model service startup timeout')
        os.execv(py, [py, '-u', '-m', 'generation.filter', '--config', str(path)])
    except Exception as exc:
        manifest = json.loads(manifest_path.read_text())
        manifest.update(status='startup_error', pid=None, error=str(exc)[:500])
        atomic_json(manifest_path, manifest)
        raise


if __name__ == '__main__':
    main()
