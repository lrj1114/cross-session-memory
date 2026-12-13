"""Compatibility entry point for the current cleaned static-campus acceptance.

The campus inventory intentionally removes low-quality historical detections, so
its checks live in browser_curated_campus_live.py. Run either script, not both.
"""
from pathlib import Path
import runpy


if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).with_name('browser_curated_campus_live.py')),
                   run_name='__main__')
