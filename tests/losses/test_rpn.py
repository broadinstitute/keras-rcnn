import keras.backend
import keras.utils
import numpy
import keras_rcnn.losses.rpn


def test_classification():
    n_anchors = 9
    rpn_cls = keras_rcnn.losses.rpn._classification(n_anchors)
    y_pred = keras.backend.variable(0.5 * numpy.ones((1, 4, 4, n_anchors)))
    y_true = keras.backend.variable(numpy.ones((1, 4, 4, 2 * n_anchors)))
    expected_loss = - numpy.log(0.5)
    loss = keras.backend.eval(rpn_cls(y_true, y_pred))
    assert numpy.isclose(expected_loss, loss)


def test_regression():
    n_anchors = 9
    rpn_reg = keras_rcnn.losses.rpn._regression(n_anchors)
    y_pred = keras.backend.variable(0.5 * numpy.ones((1, 4, 4, 4 * n_anchors)))
    y_true = keras.backend.variable(numpy.ones((1, 4, 4, 8 * n_anchors)))
    expected_loss = numpy.power(0.5, 3)
    loss = keras.backend.eval(rpn_reg(y_true, y_pred))
    assert numpy.isclose(expected_loss, loss)


def test_encode():
    features = (14, 14)
    image_shape = (224, 224)
    samples = 91

    y_true_classification = numpy.random.choice(range(0, 2), samples)
    #y_true_classification = keras.utils.to_categorical(y_true_classification)
    y_true_classification = numpy.array(y_true_classification, dtype='int').ravel()
    num_classes = numpy.max(y_true_classification) + 1
    n = y_true_classification.shape[0]
    categorical = numpy.zeros((n, num_classes))
    categorical[numpy.arange(n), y_true_classification] = 1
    y_true_classification = categorical
    y_true_classification = numpy.expand_dims(y_true_classification, 0)

    y_true_regression = numpy.random.choice(range(0, image_shape[0]), 4*samples)
    y_true_regression = y_true_regression.reshape((-1, 4))
    y_true_regression = numpy.expand_dims(y_true_regression, 0)


    y_true = numpy.concatenate([y_true_regression, y_true_classification], -1)

    bbox_labels, bbox_reg_targets, inds_inside, n_all_bbox = keras_rcnn.losses.rpn.encode(features, image_shape, y_true)

    assert bbox_labels.shape == (84, )

    assert keras.backend.int_shape(bbox_reg_targets) == (84, 4)

    assert inds_inside.shape == (84, )

    assert n_all_bbox == y_true.shape[-1] // 4 * numpy.product(y_true.shape[:3])


def test_proposal():
    anchors = 9
    image_shape = (224, 224)
    stride = 16

    y_pred_classification = numpy.random.random((1, 14, 14, 9))
    y_pred_regression = numpy.random.random((1, 14, 14, 36))

    y_pred = numpy.concatenate([y_pred_regression, y_pred_classification], -1)

    y_true = y_pred

    loss = keras_rcnn.losses.rpn.proposal(anchors, image_shape=image_shape, stride=stride)(y_true, y_pred)

    assert loss == 0.0
