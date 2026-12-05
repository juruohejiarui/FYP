"""Terminal progress and TensorBoard metrics for scoring runs."""

from contextlib import contextmanager
import sys
from time import time

from tqdm import tqdm


@contextmanager
def scoring_progress(log_dir, *, total, initial=0, desc='评分'):
    with tqdm(total=total, initial=initial, desc=desc, ascii=True) as progress:
        try:
            from tensorboard.compat.proto.event_pb2 import Event
            from tensorboard.compat.proto.summary_pb2 import Summary
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
        except ModuleNotFoundError as exc:
            if exc.name != 'tensorboard':
                raise
            tqdm.write('未安装 tensorboard，当前运行仅显示终端进度。', file=sys.stderr)
            writer = None
        else:
            writer = EventFileWriter(str(log_dir))

        processed = succeeded = initial

        def record(row):
            nonlocal processed, succeeded
            processed += 1
            progress.update()
            if writer is None:
                return
            scores = row.get('scores', {}) if 'error' not in row else {}
            succeeded += bool(scores)
            values = [
                Summary.Value(tag='progress/processed', simple_value=processed),
                Summary.Value(tag='progress/succeeded', simple_value=succeeded),
            ]
            values.extend(Summary.Value(tag=f'score/{key}', simple_value=value)
                          for key, value in scores.items())
            if 'seconds' in row:
                values.append(Summary.Value(tag='inference/seconds', simple_value=row['seconds']))
            writer.add_event(Event(wall_time=time(), step=processed, summary=Summary(value=values)))

        try:
            yield progress, record
        finally:
            if writer is not None:
                writer.close()
