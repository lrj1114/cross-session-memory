"""Small display crops of already-authorized evidence images."""
import io
import math
from PIL import Image


def encode_thumbnail(path, box=None):
    with Image.open(path) as image:
        image=image.convert('RGB')
        if box is not None:
            if len(box)!=4 or not all(math.isfinite(float(v)) for v in box):
                raise ValueError('invalid thumbnail box')
            x1,y1,x2,y2=map(float,box)
            if x2<=x1 or y2<=y1:raise ValueError('empty thumbnail box')
            pad=max(2.,min(x2-x1,y2-y1)*.06)
            bounds=(max(0,math.floor(x1-pad)),max(0,math.floor(y1-pad)),
                    min(image.width,math.ceil(x2+pad)),min(image.height,math.ceil(y2+pad)))
            if bounds[2]<=bounds[0] or bounds[3]<=bounds[1]:raise ValueError('thumbnail box outside image')
            image=image.crop(bounds)
        image.thumbnail((144,108),Image.Resampling.LANCZOS)
        stream=io.BytesIO();image.save(stream,format='JPEG',quality=85)
        return stream.getvalue()
