import keras.layers
import keras.backend
import keras.models
import numpy
import keras_rcnn.losses.rpn
import keras_rcnn.models

options = {
    "activation": "relu",
    "kernel_size": (3, 3),
    "padding": "same"
}

x = keras.layers.Input((224, 224, 3))

y = keras.layers.Conv2D(64, **options)(x)
y = keras.layers.Conv2D(64, **options)(y)

y = keras.layers.MaxPooling2D(strides=(2, 2))(y)

y = keras.layers.Conv2D(128, **options)(y)
y = keras.layers.Conv2D(128, **options)(y)

y = keras.layers.MaxPooling2D(strides=(2, 2))(y)

y = keras.layers.Conv2D(256, **options)(y)
y = keras.layers.Conv2D(256, **options)(y)
y = keras.layers.Conv2D(256, **options)(y)
y = keras.layers.Conv2D(256, **options)(y)

y = keras.layers.MaxPooling2D(strides=(2, 2))(y)

y = keras.layers.Conv2D(512, **options)(y)
y = keras.layers.Conv2D(512, **options)(y)
y = keras.layers.Conv2D(512, **options)(y)
y = keras.layers.Conv2D(512, **options)(y)

y = keras.layers.MaxPooling2D(strides=(2, 2))(y)

y = keras.layers.Conv2D(512, **options)(y)
y = keras.layers.Conv2D(512, **options)(y)
y = keras.layers.Conv2D(512, **options)(y)

y = keras.layers.Conv2D(512, **options)(y)

a = keras.layers.Conv2D(9 * 1, (1, 1), activation="sigmoid")(y)
b = keras.layers.Conv2D(9 * 4, (1, 1))(y)

y = keras.layers.concatenate([a, b])

model = keras.models.Model(x, y)

loss = keras_rcnn.losses.rpn.proposal(9, (224, 224), 16)
#loss = keras_rcnn.losses.rpn.test(9, (224, 224), 16)
model.compile("adam", loss=loss)#'categorical_crossentropy')#


input_x = numpy.array(numpy.random.random((1, 224, 224, 3)), dtype=numpy.float32)
#output_y = numpy.array(numpy.random.random((1, 14, 14, 9 * 5)), dtype=numpy.float32)
output_y = numpy.array(numpy.random.random((1, 84, 4)), dtype=numpy.float32)#84 samples: 4 coordinates
model.fit(x=input_x, y=output_y)
