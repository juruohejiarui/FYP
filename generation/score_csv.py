"""CSV layouts shared by scoring, experiment analysis, and stage1 selection."""

import csv
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

csv.field_size_limit(sys.maxsize)

SCORE_KEYS = ('overall', 'information', 'disease_specificity', 'clarity',
              'completeness', 'interaction', 'standalone')
SCORES = {'dialogue_id': int, 'source_uid': str, **dict.fromkeys(SCORE_KEYS, int)}
CASES = {'dialogue_id': int, 'source_uid': str, 'source': str,
         'original_dialogue_id': json.loads, 'meta': json.loads, 'dialogue': json.loads}
DETAIL = {**SCORES, 'status': str, 'content': json.loads, 'error': json.loads}
SELECTION = {**SCORES, 'label_status': str, 'label': json.loads}

TRIAL_SCORES = {'source_uid': str, 'mode': str, 'fewshot': json.loads,
                'budget': int, 'repeat': int, **dict.fromkeys(SCORE_KEYS, int)}
TRIALS = {**TRIAL_SCORES, 'structured': json.loads, 'input_tokens': int, 'seconds': json.loads,
          'usage': json.loads, 'finish_reason': str, 'content': json.loads, 'error': json.loads,
          'reasoning_chars': int, 'reasoning_tokens_measured': int, 'precision': str,
          'prompt_sha256': str, 'start_time': float, 'end_time': float, 'sample_number': int,
          'effort': str, 'seed': int}
GROUP_SCORES = {'condition': str, 'source_uid': str, **dict.fromkeys(SCORE_KEYS, int)}
MATRIX = {'sample_number': int, 'source_uid': str, 'first_patient': str,
          'overall_range': int, 'sum_dimension_ranges': int, 'condition': str,
          **dict.fromkeys(SCORE_KEYS, int)}


def input_path(path):
    """Prefer the new table while accepting an older output directory."""
    legacy = path.with_suffix('.jsonl')
    return path if path.exists() or not legacy.exists() else legacy


def decode_row(schema, cells):
    if None in cells or any(cells[key] is None for key in schema):
        raise ValueError('Wrong number of CSV columns')
    row = {key: decode(cells[key]) for key, decode in schema.items() if cells[key] != ''}
    scores = {key: row.pop(key) for key in SCORE_KEYS if key in row}
    if scores:
        row['scores'] = scores
    return row


def read_rows(path, schema, *, follow=False, repair=False):
    """Read typed rows. A live writer may have an incomplete final record."""
    path = input_path(path)
    mode = 'rb+' if repair else 'rb'
    with path.open(mode) as stream:
        if path.suffix == '.jsonl':
            while raw := stream.readline():
                offset = stream.tell() - len(raw)
                if raw.strip():
                    try:
                        row = json.loads(raw)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        if raw.endswith(b'\n') or not (follow or repair):
                            raise
                        if repair:
                            stream.truncate(offset)
                        break
                    yield row
                    if repair and not raw.endswith(b'\n'):
                        stream.seek(0, 2)
                        stream.write(b'\n')
            return

        last_line = b''

        def lines():
            nonlocal last_line
            while raw := stream.readline():
                last_line = raw
                yield raw.decode('utf-8')

        reader = csv.reader(lines(), strict=True)
        header = next(reader, None)
        if repair and not last_line.endswith(b'\n'):
            stream.truncate(0)
            return
        if header != list(schema):
            raise ValueError(f'{path}: unexpected CSV header')
        while True:
            offset = stream.tell()
            try:
                cells = next(reader, None)
                if cells is None:
                    break
                row = decode_row(schema, dict(zip(schema, cells, strict=True)))
            except (csv.Error, ValueError):
                if last_line.endswith(b'\n') or not (follow or repair):
                    raise ValueError(f'{path}: corrupt CSV record at byte {offset}') from None
                if repair:
                    stream.truncate(offset)
                break
            if not last_line.endswith(b'\n') and (follow or repair):
                if repair:
                    stream.truncate(offset)
                break
            yield row


class ScoreWriter:
    def __init__(self, stream, schema):
        self.schema = schema
        self.writer = csv.DictWriter(stream, fieldnames=list(schema), lineterminator='\r\n')
        if stream.tell() == 0:
            self.writer.writeheader()

    def write(self, row):
        fields = dict(row)
        fields.update(fields.pop('scores', {}))
        self.writer.writerow({
            key: json.dumps(value, ensure_ascii=False, separators=(',', ':'))
            if self.schema.get(key) is json.loads else value
            for key, value in fields.items()
        })


def write_rows(path, schema, rows):
    with NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent,
                            prefix=f'.{path.name}.', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = ScoreWriter(stream, schema)
            for row in rows:
                writer.write(row)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def matrix_rows(matrix, conditions):
    for row in matrix:
        scores = row['scores']
        fields = {key: value for key, value in row.items() if key != 'scores'}
        for condition in conditions:
            yield {**fields, 'condition': condition, 'scores': scores.get(condition, {})}
