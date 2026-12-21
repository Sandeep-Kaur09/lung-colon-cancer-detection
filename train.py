import argparse, json
from pathlib import Path
from src.preprocessing import discover_classes
from src.model import build_model
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data'); p.add_argument('--epochs',type=int,default=20); p.add_argument('--batch-size',type=int,default=32); a=p.parse_args()
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    classes=discover_classes(Path(a.data)/'train')
    train_gen=ImageDataGenerator(rescale=1/255,rotation_range=15,horizontal_flip=True,vertical_flip=True,zoom_range=0.1)
    val_gen=ImageDataGenerator(rescale=1/255)
    train=train_gen.flow_from_directory(Path(a.data)/'train',target_size=(224,224),batch_size=a.batch_size,classes=classes)
    val=val_gen.flow_from_directory(Path(a.data)/'validation',target_size=(224,224),batch_size=a.batch_size,classes=classes)
    model=build_model(len(classes)); model.fit(train,validation_data=val,epochs=a.epochs)
    Path('models').mkdir(exist_ok=True); model.save('models/cancer_classifier.keras')
    Path('models/classes.json').write_text(json.dumps(classes,indent=2))
    print('Saved model for classes:',classes)
if __name__=='__main__': main()
