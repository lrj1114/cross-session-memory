"""One in-flight RGB-D perception request in a fresh Python/CUDA process.

The ``spawn`` context is mandatory: a child never inherits an initialized CUDA
runtime by forking the localization process. A synchronous pipe send copies the
current arrays before localization can reuse them; replies are checked against
the exact request, frame and sensor timestamp.
"""
from __future__ import annotations

import multiprocessing
import os
import time
import traceback


def _serve_perception(connection, options, model_factory):
    started = time.perf_counter()
    try:
        import cv2
        import torch
        cv2.setNumThreads(2)
        torch.set_num_threads(2)
        if model_factory is None:
            from .realtime_perception import SafetyPerception
            model_factory = SafetyPerception
        model = model_factory(**options)
        # Model packages can change OpenCV's global thread count on import.
        cv2.setNumThreads(2)
        torch.set_num_threads(2)
        connection.send({'type': 'ready', 'pid': os.getpid(), 'startup_s': time.perf_counter()-started,
                         'device': options.get('device'), 'torch_threads': torch.get_num_threads(),
                         'cv_threads': cv2.getNumThreads()})
        while True:
            request = connection.recv()
            if request.get('type') == 'close':
                break
            try:
                result = model.process(*request['args'], **request['kwargs'])
                connection.send({'type': 'result', 'request_id': request['request_id'], 'result': result})
            except Exception as error:
                connection.send({'type': 'error', 'request_id': request['request_id'],
                                 'error': f'{type(error).__name__}: {error}', 'traceback': traceback.format_exc()})
    except (EOFError, BrokenPipeError):
        pass  # The owning process closed or died; no detached sensor work remains.
    except Exception as error:
        try:
            connection.send({'type': 'error', 'error': f'{type(error).__name__}: {error}',
                             'traceback': traceback.format_exc()})
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


class _FrameResult:
    def __init__(self, owner, request_id, frame_id, timestamp, submitted, submit_ms):
        self.owner, self.request_id = owner, request_id
        self.frame_id, self.timestamp = frame_id, timestamp
        self.submitted, self.submit_ms = submitted, submit_ms
        self.resolved, self.value, self.error = False, None, None

    def result(self, timeout=None):
        if not self.resolved:
            try:
                self.value = self.owner._receive(self, timeout)
            except TimeoutError:
                raise  # A timed-out caller may still wait for this exact request.
            except Exception as error:
                self.error = error
            self.resolved = True
        if self.error is not None:
            raise self.error
        return self.value


class SpawnSafetyPerception:
    """Minimal executor interface used by ``process_rgbd``; at most one request.

    ``model_factory`` is an injectable, importable CPU fixture for tests. Normal
    callers leave it unset and construct the actual DAAAM/DINO adapter in the
    child. Initialization returns only when those models have loaded.
    """
    def __init__(self, *, device='cuda:1', startup_timeout_s=180., request_timeout_s=120.,
                 model_factory=None, **model_options):
        self.context = multiprocessing.get_context('spawn')
        self.connection, child = self.context.Pipe(duplex=True)
        self.process_handle = self.context.Process(target=_serve_perception,
            args=(child, {'device': device, **model_options}, model_factory),
            name='raw-safety-perception', daemon=True)
        self.pending, self.next_request, self.closed = None, 0, False
        self.request_timeout_s = float(request_timeout_s)
        self.process_handle.start()
        child.close()
        try:
            ready = self._message(float(startup_timeout_s))
            if ready.get('type') != 'ready':
                raise RuntimeError('perception startup failed: '+ready.get('error', repr(ready)))
            self.ready = ready
        except Exception:
            self.shutdown(wait=False)
            raise

    def _message(self, timeout):
        if not self.connection.poll(timeout):
            if not self.process_handle.is_alive():
                raise RuntimeError(f'perception worker exited with code {self.process_handle.exitcode}')
            raise TimeoutError('perception worker did not return before the request timeout')
        try:
            return self.connection.recv()
        except (EOFError, OSError) as error:
            raise RuntimeError('perception worker closed its connection') from error

    def submit(self, function, rgb, frame_id, timestamp, *, depth=None, camera_intrinsics=None):
        if self.closed:
            raise RuntimeError('perception worker has been closed')
        if getattr(function, '__self__', None) is not self or getattr(function, '__name__', None) != 'process':
            raise ValueError('this executor only accepts its own perception.process method')
        if self.pending is not None:
            raise RuntimeError('one perception frame is already in flight; await it before submitting another')
        submitted = time.perf_counter()
        request_id = self.next_request
        self.next_request += 1
        self.connection.send({'type': 'frame', 'request_id': request_id,
            'args': (rgb, frame_id, timestamp), 'kwargs': {'depth': depth, 'camera_intrinsics': camera_intrinsics}})
        future = _FrameResult(self, request_id, frame_id, float(timestamp), submitted,
                              (time.perf_counter()-submitted)*1000)
        self.pending = future
        return future

    def _receive(self, future, timeout):
        if self.pending is not future:
            raise RuntimeError('perception response has no matching pending request')
        message = self._message(self.request_timeout_s if timeout is None else timeout)
        self.pending = None
        if message.get('request_id') != future.request_id:
            raise RuntimeError('perception response request ID mismatch')
        if message.get('type') != 'result':
            raise RuntimeError('perception inference failed: '+message.get('error', repr(message)))
        result = message['result']
        if (result.get('frame_id') != future.frame_id
                or result.get('timestamp') != future.timestamp):
            raise RuntimeError('perception returned a different source frame or timestamp')
        result['timings'] = {**result.get('timings', {}),
            'perception_submit_ms': future.submit_ms,
            'perception_roundtrip_ms': (time.perf_counter()-future.submitted)*1000}
        return result

    def process(self, rgb, frame_id, timestamp, *, depth=None, camera_intrinsics=None):
        return self.submit(self.process, rgb, frame_id, timestamp,
                           depth=depth, camera_intrinsics=camera_intrinsics).result()

    def shutdown(self, wait=True, *, cancel_futures=False):
        if self.closed:
            return
        self.closed = True
        try:
            if wait and self.pending is not None and not cancel_futures:
                try:
                    self.pending.result(timeout=5.)
                except Exception:
                    pass
            if self.process_handle.is_alive():
                try:
                    self.connection.send({'type': 'close'})
                except (EOFError, BrokenPipeError, OSError):
                    pass
            self.connection.close()
            self.process_handle.join(timeout=5. if wait else .1)
            if self.process_handle.is_alive():
                self.process_handle.terminate()
                self.process_handle.join(timeout=2.)
            if self.process_handle.is_alive():
                self.process_handle.kill()
                self.process_handle.join(timeout=2.)
        finally:
            self.pending = None

    def __enter__(self):return self
    def __exit__(self, *exception):self.shutdown()
