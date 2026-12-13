"""Canonical private-data viewer: clean RGB mesh and explicit date/layer controls.
Legacy debug renderer preserved as render_temporal_scene_legacy_20261105.py.
"""
from pathlib import Path
import runpy
if __name__ == '__main__':
 runpy.run_path(str(Path(__file__).with_name('render_clean_temporal_scene.py')),run_name='__main__')
