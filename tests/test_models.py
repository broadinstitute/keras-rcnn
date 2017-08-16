import keras.backend
import keras.engine
import keras.layers
import keras.utils
import keras.models
import numpy
import skimage.io
import tensorflow
import keras_resnet.models
import keras_resnet.blocks
import keras_rcnn.backend
import keras_rcnn.classifiers
import keras_rcnn.datasets.malaria
import keras_rcnn.layers
import keras_rcnn.losses.rcnn
import keras_rcnn.layers.object_detection
import keras_rcnn.preprocessing

import sklearn.preprocessing
import skimage.transform


def test_resnet50_rcnn():
    '''
    num_proposals = 2000
    num_classes = 20
    image = keras.layers.Input((16,16,64), name='features')
    rpn_bboxes = keras.layers.Input((num_proposals, 4), name='proposals')

    gt_bboxes = keras.layers.Input((10, 4), name='gt_bboxes')
    gt_classes = keras.layers.Input((10, num_classes), name='gt_classes')

    target_boxes, target_classes, target_regr  = keras_rcnn.layers.ProposalTarget()([rpn_bboxes, gt_bboxes, gt_classes])

    feats = keras_rcnn.layers.RegionOfInterest()([image, target_boxes])

    feats = keras.layers.TimeDistributed(keras.layers.Flatten(), name='flatten')(feats)
    feats = keras.layers.TimeDistributed(keras.layers.Dense(num_classes, activation='softmax'), name='classifier')(feats)

    model = keras.models.Model([rpn_bboxes, gt_bboxes, gt_classes, image], feats)

    #regression = keras_rcnn.losses.rcnn.regression(num_classes)
    model.compile("adam", 'mae')# keras_rcnn.losses.rcnn.classification)
    x1 = numpy.random.rand(1, num_proposals, 4)
    x2 = numpy.random.rand(1, 10, 4)

    img = numpy.random.rand(1, 16, 16, 64)

    x1[:,:,2] += x1[:,:,0]
    x1[:,:,3] += x1[:,:,1]

    x2[:,:,2] += x2[:,:,0]
    x2[:,:,3] += x2[:,:,1]

    x3 = numpy.zeros((1, 10, num_classes))
    x3[0,:5,12] = 1
    x3[0,5:,1] = 1

    P = model.predict([x1, x2, x3, img])
    '''
    image = keras.layers.Input((224, 224, 3), name="image")

    # Bounding boxes are the ground truth bounding boxes
    bounding_boxes = keras.layers.Input((None, 4), name="bounding_boxes")

    num_classes = 3
    labels = keras.layers.Input((None, num_classes), name="labels")

    # Metadata is a 3-tuple that contains the feature width, feature height, and scale
    metadata = keras.layers.Input((3,), name="metadata")

    options = {
        "activation": "relu",
        "kernel_size": (3, 3),
        "padding": "same"
    }

    features = keras.layers.Conv2D(64, **options)(image)
    features = keras.layers.Conv2D(64, **options)(features)

    features = keras.layers.MaxPooling2D(strides=(2, 2))(features)

    features = keras.layers.Conv2D(128, **options)(features)
    features = keras.layers.Conv2D(128, **options)(features)

    features = keras.layers.MaxPooling2D(strides=(2, 2))(features)

    features = keras.layers.Conv2D(256, **options)(features)
    features = keras.layers.Conv2D(256, **options)(features)
    features = keras.layers.Conv2D(256, **options)(features)

    features = keras.layers.MaxPooling2D(strides=(2, 2))(features)

    features = keras.layers.Conv2D(512, **options)(features)
    features = keras.layers.Conv2D(512, **options)(features)
    features = keras.layers.Conv2D(512, **options)(features)

    features = keras.layers.MaxPooling2D(strides=(2, 2))(features)

    features = keras.layers.Conv2D(512, **options)(features)
    features = keras.layers.Conv2D(512, **options)(features)
    features = keras.layers.Conv2D(512, **options)(features)

    convolution_3x3 = keras.layers.Conv2D(512, **options)(features)

    deltas = keras.layers.Conv2D(9 * 4, (1, 1), name="deltas")(convolution_3x3)
    scores = keras.layers.Conv2D(9 * 2, (1, 1), name="scores", activation="sigmoid")(convolution_3x3)

    rpn_labels, bounding_box_targets = keras_rcnn.layers.AnchorTarget()([scores, bounding_boxes, image])

    deltas = keras_rcnn.layers.RPNRegressionLoss(9)([deltas, bounding_box_targets, rpn_labels])
    scores = keras_rcnn.layers.RPNClassificationLoss(9)([scores, rpn_labels])

    proposals = keras_rcnn.layers.ObjectProposal()([metadata, deltas, scores])

    proposals, labels_targets, bounding_box_targets = keras_rcnn.layers.ProposalTarget()([proposals, bounding_boxes, labels])

    y = keras_rcnn.layers.RegionOfInterest()([features, proposals])

    y = keras.layers.TimeDistributed(keras.layers.Flatten())(y)

    y = keras.layers.TimeDistributed(keras.layers.Dense(4096, activation="relu"))(y)
    y = keras.layers.TimeDistributed(keras.layers.Dense(4096, activation="relu"))(y)

    klass = keras.layers.TimeDistributed(keras.layers.Dense(num_classes, activation="softmax"))(y)
    boxes = keras.layers.TimeDistributed(keras.layers.Dense(4, activation="linear"))(y)

    model = keras.models.Model([image, bounding_boxes, metadata, labels], [boxes, klass])
    regression = keras_rcnn.losses.rcnn.regression(num_classes)

    model.compile("adam", [regression, keras_rcnn.losses.rcnn.classification])

    training, test = keras_rcnn.datasets.malaria.load_data()
    generator = keras_rcnn.preprocessing.ObjectDetectionGenerator()

    generator = generator.flow(training)
    x_image, x_boxes = generator.next()
    x_metadata = numpy.expand_dims([224, 224, 3], 0)
    x_labels = keras.utils.to_categorical(numpy.random.choice((1.0, 2.0), (x_boxes.shape[1],)))
    x_labels = numpy.expand_dims(x_labels, 0)
    model.predict([x_image, x_boxes, x_metadata, x_labels])
    model.fit([x_image, x_boxes, x_metadata, x_labels], [bounding_box_targets, labels_targets], epochs=10)


'''
def test_rpn():
    image = keras.layers.Input((224, 224, 3), name="image")

    # Bounding boxes are the ground truth bounding boxes
    bounding_boxes = keras.layers.Input((None, 4), name="bounding_boxes")

    labels = keras.layers.Input((None, 2), name="labels")

    # Metadata is a 3-tuple that contains the feature width, feature height, and scale
    metadata = keras.layers.Input((3,), name="metadata")

    options = {
        "activation": "relu",
        "kernel_size": (3, 3),
        "padding": "same"
    }

    features = keras.layers.Conv2D(64, **options)(image)
    features = keras.layers.Conv2D(64, **options)(features)

    features = keras.layers.MaxPooling2D(strides=(2, 2))(features)

    features = keras.layers.Conv2D(128, **options)(features)
    features = keras.layers.Conv2D(128, **options)(features)

    features = keras.layers.MaxPooling2D(strides=(2, 2))(features)

    features = keras.layers.Conv2D(256, **options)(features)
    features = keras.layers.Conv2D(256, **options)(features)
    features = keras.layers.Conv2D(256, **options)(features)

    features = keras.layers.MaxPooling2D(strides=(2, 2))(features)

    features = keras.layers.Conv2D(512, **options)(features)
    features = keras.layers.Conv2D(512, **options)(features)
    features = keras.layers.Conv2D(512, **options)(features)

    features = keras.layers.MaxPooling2D(strides=(2, 2))(features)

    features = keras.layers.Conv2D(512, **options)(features)
    features = keras.layers.Conv2D(512, **options)(features)
    features = keras.layers.Conv2D(512, **options)(features)

    convolution_3x3 = keras.layers.Conv2D(512, **options)(features)

    deltas = keras.layers.Conv2D(9 * 4, (1, 1), name="deltas")(convolution_3x3)
    scores = keras.layers.Conv2D(9 * 2, (1, 1), name="scores", activation="sigmoid")(convolution_3x3)

    rpn_labels, bounding_box_targets = keras_rcnn.layers.AnchorTarget()([scores, bounding_boxes, image])

    deltas = keras_rcnn.layers.RPNRegressionLoss(9)([deltas, bounding_box_targets, rpn_labels])
    scores = keras_rcnn.layers.RPNClassificationLoss(9)([scores, rpn_labels])

    model = keras.models.Model([image, bounding_boxes, metadata, labels], [deltas, scores])
    model.compile("adam", None)

    training, test = keras_rcnn.datasets.malaria.load_data()
    generator = keras_rcnn.preprocessing.ObjectDetectionGenerator()

    generator = generator.flow(training)
    x_image, x_boxes = generator.next()
    x_metadata = numpy.expand_dims([224, 224, 3], 0)
    x_labels = keras.utils.to_categorical(numpy.random.choice((0.0, 1.0), (x_boxes.shape[1],)))
    x_labels = numpy.expand_dims(x_labels, 0)

    model.fit([x_image, x_boxes, x_metadata, x_labels], epochs=10)

'''