"""Restore the owned FP8 service if absent, then resume disease annotations."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import time

from .launch import service_command
from .pipeline import HERE, ROOT, api, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=HERE / 'disease_config.json')
    args = parser.parse_args()
    import json
    path = args.config.resolve(); config = json.loads(path.read_text())
    service = load_config(HERE / 'config.json')
    for key in ('model_path', 'served_model_name', 'base_url', 'context_length', 'concurrency'):
        if config[key] != service[key]:
            raise RuntimeError(f'Disease/service config mismatch: {key}')
    os.chdir(ROOT)

    def ready():
        try:
            models = api(config, '/v1/models')['data']
        except Exception:
            return False
        if not any(m['id'] == config['served_model_name']
                   and Path(m['root']).resolve() == Path(config['model_path']).resolve()
                   and m['max_model_len'] >= config['context_length'] for m in models):
            raise RuntimeError('Existing API serves a different model/context; left untouched')
        return True

    if not ready():
        s = service['service']
        probe = socket.socket(); probe.settimeout(2)
        try:
            occupied = probe.connect_ex((s['host'], s['port'])) == 0
        finally:
            probe.close()
        if occupied:
            raise RuntimeError('API port is occupied but not ready; left untouched')
        screens = subprocess.run(['screen', '-ls'], capture_output=True, text=True).stdout
        if '.qwen-filter-server' in screens:
            raise RuntimeError('Model screen already exists but API is not ready; left untouched')
        env_path = str(Path(s['python']).parent) + os.pathsep + os.environ.get('PATH', '')
        subprocess.run(['screen', '-dmS', 'qwen-filter-server', 'env', 'VLLM_LOGGING_LEVEL=WARNING',
                        'PATH=' + env_path, *service_command(service)], check=True)
        print('Restoring FP8 service; disease annotations resume when ready.', flush=True)
        for _ in range(240):
            if ready():
                break
            time.sleep(5)
        else:
            raise RuntimeError('FP8 service startup timeout')
    py = service['service']['python']
    os.execv(py, [py, '-u', '-m', 'generation.filter.disease', '--config', str(path)])


if __name__ == '__main__':
    main()
