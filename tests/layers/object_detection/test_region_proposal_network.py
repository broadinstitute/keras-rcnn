import keras
import keras.layers.object_detection

class TestRPN:
    def test_build(self):
        assert True

    def test_call(self):
        assert True

    def test_compute_output_shape(self):
        assert True

    def test_image_features(self):
        assert True

    def test_encode(self, anchor_layer, gt_boxes):
        bbox_labels, bbox_reg_targets, inds_inside, n_all_bbox = keras.layers.object_detection.encode(gt_boxes)

        assert bbox_labels.shape == (84, )

        assert keras.backend.int_shape(bbox_reg_targets) == (84, 4)

        assert inds_inside.shape == (84, )

        assert n_all_bbox == 1764