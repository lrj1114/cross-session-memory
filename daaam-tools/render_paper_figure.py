"""Render the generated paper SVG into matching PNG/PDF with system GI/Rsvg."""
import xml.etree.ElementTree as ET
from pathlib import Path
import gi,cairo
gi.require_version('Rsvg','2.0')
from gi.repository import Rsvg
p=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide/论文式展示图.svg')
root=ET.parse(p).getroot();w,h=int(root.attrib['width']),int(root.attrib['height'])
handle=Rsvg.Handle.new_from_file(str(p));rect=Rsvg.Rectangle();rect.x=0;rect.y=0;rect.width=w;rect.height=h
surface=cairo.ImageSurface(cairo.FORMAT_ARGB32,w,h);handle.render_document(cairo.Context(surface),rect);surface.write_to_png(str(p.with_suffix('.png')))
pdf=cairo.PDFSurface(str(p.with_suffix('.pdf')),w,h);handle.render_document(cairo.Context(pdf),rect);pdf.finish()
print('PNG/PDF rendered:',w,h)
