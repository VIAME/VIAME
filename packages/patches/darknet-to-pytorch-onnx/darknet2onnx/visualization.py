import numpy as np
from viame.image_kernels import draw_rect, draw_text, text_size
from viame.utilities.imageops import read_image, swap_channels, write_image


def plot_boxes_cv2(image_path, boxes, savename=None, label_names=None, color=None):
    # BGR, as cv2.imread gave it, so the colours below keep their meaning
    img = np.ascontiguousarray(swap_channels(read_image(image_path)))
    colors = np.array([[1, 0, 1], [0, 0, 1], [0, 1, 1], [0, 1, 0], [1, 1, 0], [1, 0, 0]], dtype=np.float32)

    def get_color(c, x, max_val):
        ratio = float(x) / max_val * 5
        i = int(np.floor(ratio))
        j = int(np.ceil(ratio))
        ratio = ratio - i
        r = (1 - ratio) * colors[i][c] + ratio * colors[j][c]
        return int(r * 255)

    # remove batch dim
    pred_boxes = boxes[:, :4]
    pred_confs = boxes[:, 4]
    pred_classes = boxes[:, 5]

    width = img.shape[1]
    height = img.shape[0]
    for i in range(len(pred_boxes)):
        box = pred_boxes[i].astype(int)
        bbox_thick = int(0.6 * (height + width) / 600)
        if color:
            rgb = color
        else:
            rgb = (255, 0, 0)
        if label_names:
            x1, y1, x2, y2 = box
            cls_conf = pred_confs[i]
            cls_id = pred_classes[i].astype(int)
            classes = len(label_names)
            offset = cls_id * 123457 % classes
            red = get_color(2, offset, classes)
            green = get_color(1, offset, classes)
            blue = get_color(0, offset, classes)
            if color is None:
                rgb = (red, green, blue)
            msg = str(label_names[cls_id])+" "+str(round(cls_conf,3))
            # VIAME's 5x7 bitmap font at scale 2 is nearest Hershey at 0.7
            t_size = text_size(msg, 2)
            c1, c2 = (x1,y1), (x2, y2)
            # print(c1)
            # print(c2)
            c3 = (c1[0] + t_size[0], c1[1] - t_size[1] - 3)
            # draw_rect's far corner is exclusive where cv2.rectangle's is inclusive
            draw_rect(img, c1[0], c3[1], c3[0] + 1, c1[1] + 1, rgb, -1)
            # draw_text places the top left where putText placed the baseline
            draw_text(img, msg, c1[0], c1[1] - 2 - t_size[1], (0, 0, 0), 2)

        draw_rect(img, c1[0], c1[1], c2[0] + 1, c2[1] + 1, rgb, bbox_thick)

    if savename:
        print("save plot results to %s" % savename)
        write_image(savename, swap_channels(img))

    return img


def load_label_names(namesfile):
    label_names = []
    with open(namesfile, 'r') as fp:
        lines = fp.readlines()
    for line in lines:
        line = line.rstrip()
        label_names.append(line)
    return label_names
