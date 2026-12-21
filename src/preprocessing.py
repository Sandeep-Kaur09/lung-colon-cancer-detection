from pathlib import Path
import numpy as np
from PIL import Image
IMAGE_SIZE=(224,224)
def load_image(path,size=IMAGE_SIZE):
    image=Image.open(path).convert('RGB').resize(size)
    return np.asarray(image,dtype=np.float32)/255.0
def discover_classes(root):
    root=Path(root)
    if not root.exists(): raise FileNotFoundError(f'Dataset folder not found: {root}')
    classes=sorted(p.name for p in root.iterdir() if p.is_dir())
    if not classes: raise ValueError('No class folders found')
    return classes
