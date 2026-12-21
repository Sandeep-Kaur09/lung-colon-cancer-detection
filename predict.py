import argparse, json
from pathlib import Path
import numpy as np
from src.preprocessing import load_image
def main():
    p=argparse.ArgumentParser(); p.add_argument('--image',required=True); p.add_argument('--model',required=True); a=p.parse_args()
    from tensorflow import keras
    classes=json.loads(Path('models/classes.json').read_text())
    model=keras.models.load_model(a.model)
    probs=model.predict(np.expand_dims(load_image(a.image),0))[0]
    i=int(np.argmax(probs)); print(f'Predicted class: {classes[i]} ({probs[i]:.2%} model confidence)')
    print('Academic project only - not for medical diagnosis.')
if __name__=='__main__': main()
