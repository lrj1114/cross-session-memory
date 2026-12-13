"""Render native-SVG diagram previews using the system Python GI/Rsvg installation."""
from pathlib import Path
import json,gi,cairo
gi.require_version('Rsvg','2.0')
from gi.repository import Rsvg
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide')
for p in json.loads((R/'diagram-manifest.json').read_text())['pages']:
 source=R/(p['page']+'.svg')
 if not source.exists():continue
 w,h=p.get('width',1840),p.get('height',1160);handle=Rsvg.Handle.new_from_file(str(source));surface=cairo.ImageSurface(cairo.FORMAT_ARGB32,w,h);context=cairo.Context(surface);rect=Rsvg.Rectangle();rect.x=0;rect.y=0;rect.width=w;rect.height=h;handle.render_document(context,rect);surface.write_to_png(str(source.with_suffix('.png')))
print('All current diagram PNG previews regenerated')
