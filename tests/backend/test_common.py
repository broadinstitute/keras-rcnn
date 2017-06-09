import keras_rcnn.backend
import numpy
import numpy.testing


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

    numpy.testing.assert_array_equal(x, y)


def test_clip():
    pass


def test_shift():
    x = (1764, 4)

    y = keras_rcnn.backend.shift((14, 14), 16).shape

    assert x == y

def test_inside_image():
    y_pred = numpy.array([[0, 0, 0, 0], [1, 2, 3, 4], [-1, 3, 5, 0], [1, 2, 3, 400]])
    img_info = (100, 200, 1)
    inds_inside = numpy.array([1, 1, 0, 0])
    assert inds_inside, y_pred[inds_inside] == keras_rcnn.backend._inside_image(y_pred, img_info)
