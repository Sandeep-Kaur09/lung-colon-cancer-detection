import numpy as np
from PIL import Image
from src.preprocessing import load_image, discover_classes
def test_load_image(tmp_path):
    path=tmp_path/'x.png'; Image.new('RGB',(10,10),(255,0,0)).save(path)
    arr=load_image(path); assert arr.shape==(224,224,3); assert arr.max()<=1.0
def test_classes(tmp_path):
    (tmp_path/'lung').mkdir(); (tmp_path/'colon').mkdir()
    assert discover_classes(tmp_path)==['colon','lung']
