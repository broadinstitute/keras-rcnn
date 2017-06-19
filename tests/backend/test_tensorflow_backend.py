import numpy
import keras.backend
import keras_rcnn.backend
import tensorflow

def test_overlapping():
    stride = 16
    features = (14, 14)
    img_info = (224, 224, 1)
    gt_boxes = tensorflow.zeros((91, 4))

    all_anchors = keras_rcnn.backend.shift(features, stride)

    inds_inside, all_inside_anchors = keras_rcnn.backend.inside_image(all_anchors, img_info)

    argmax_overlaps_inds, max_overlaps, gt_argmax_overlaps_inds = keras_rcnn.backend.overlapping(gt_boxes, all_inside_anchors, inds_inside)

    assert argmax_overlaps_inds.shape == (84, )

    assert max_overlaps.shape == (84, )

    assert gt_argmax_overlaps_inds.shape == (91, )


def test_label():
    stride = 16
    feat_h, feat_w = (14, 14)
    img_info = (224, 224, 1)

    gt_boxes = tensorflow.zeros((91, 4))

    all_bbox = keras_rcnn.backend.shift((feat_h, feat_w), stride)

    inds_inside, all_inside_bbox = keras_rcnn.backend.inside_image(all_bbox, img_info)

    argmax_overlaps_inds, bbox_labels = keras_rcnn.backend.label(gt_boxes, all_inside_bbox, inds_inside)

    assert argmax_overlaps_inds.shape == (84, )

    assert bbox_labels.shape == (84, )


def test_shift():
    x = (1764, 4)

    y = keras_rcnn.backend.shift((14, 14), 16).shape

    assert x == y


def test_inside_image():
    stride = 16
    features = (14, 14)

    all_anchors = keras_rcnn.backend.shift(features, stride)

    img_info = (224, 224, 1)

    inds_inside, all_inside_anchors = keras_rcnn.backend.inside_image(all_anchors, img_info)

    assert inds_inside.shape == (84,)

    assert all_inside_anchors.shape == (84, 4)


def test_crop_and_resize():
    image = keras.backend.variable(numpy.random.random((1, 28, 28, 3)))
    regions = keras.backend.variable(numpy.array([[3, 3, 8, 10],
                                                  [5, 1, 12, 12]]))
    size = [7, 7]
    slices = keras_rcnn.backend.crop_and_resize(image, regions, size)
    assert keras.backend.eval(slices).shape == (2, 7, 7, 3)


def test_bbox_overlaps():
    boxes = numpy.zeros((84, 4))
    query_boxes = numpy.zeros((5, 4))
    overlaps = keras_rcnn.backend.bbox_overlaps(boxes, query_boxes)
    assert overlaps.shape == (84, 5)