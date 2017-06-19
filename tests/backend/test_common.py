import keras_rcnn.backend
import numpy
import numpy.testing
import keras
import keras.backend

def test_anchor():
    x = numpy.array(
      [[ -84.,  -40.,  99.,  55.],
       [-176.,  -88., 191., 103.],
       [-360., -184., 375., 199.],
       [ -56.,  -56.,  71.,  71.],
       [-120., -120., 135., 135.],
       [-248., -248., 263., 263.],
       [ -36.,  -80.,  51.,  95.],
       [ -80., -168.,  95., 183.],
       [-168., -344., 183., 359.]]
    )

    y = keras_rcnn.backend.anchor()
    x == y


def test_clip():
    pass

'''
def test_regression(anchor_layer, gt_boxes):
    _, y_true, inds_inside, _ = anchor_layer.call(gt_boxes)

    y_true = keras.backend.eval(y_true)

    # anchor_layer.regression(y_true, y_pred, inds_inside)

    assert True


def test_compute_output_shape(anchor_layer):
    assert anchor_layer.compute_output_shape((14, 14)) == (None, None, 4)
'''

