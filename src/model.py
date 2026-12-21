def build_model(num_classes,input_shape=(224,224,3)):
    from tensorflow import keras
    from tensorflow.keras import layers
    inputs=keras.Input(shape=input_shape)
    x=layers.Rescaling(1.0)(inputs)
    for filters in (32,64,128):
        x=layers.Conv2D(filters,3,padding='same',activation='relu')(x)
        x=layers.BatchNormalization()(x)
        x=layers.MaxPooling2D()(x)
        x=layers.Dropout(0.25)(x)
    x=layers.GlobalAveragePooling2D()(x)
    x=layers.Dense(128,activation='relu')(x)
    x=layers.Dropout(0.4)(x)
    outputs=layers.Dense(num_classes,activation='softmax')(x)
    model=keras.Model(inputs,outputs,name='lung_colon_cnn')
    model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
    return model
