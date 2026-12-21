from src.config import IMAGE_SIZE
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--model',required=True); a=p.parse_args()
    from tensorflow import keras
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    classes=json.loads(Path('models/classes.json').read_text())
    gen=ImageDataGenerator(rescale=1/255).flow_from_directory(a.data,target_size=IMAGE_SIZE,shuffle=False,classes=classes)
    model=keras.models.load_model(a.model); pred=np.argmax(model.predict(gen),axis=1)
    print(classification_report(gen.classes,pred,target_names=classes)); print(confusion_matrix(gen.classes,pred))
if __name__=='__main__': main()
