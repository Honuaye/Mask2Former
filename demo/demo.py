# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from: https://github.com/facebookresearch/detectron2/blob/master/demo/demo.py
import argparse
import glob
import multiprocessing as mp
import os

# fmt: off
import sys
sys.path.insert(1, os.path.join(sys.path[0], '..'))
# fmt: on

import tempfile
import time
import warnings

import cv2
import numpy as np
import tqdm

from detectron2.config import get_cfg
from detectron2.data.detection_utils import read_image
from detectron2.projects.deeplab import add_deeplab_config
from detectron2.utils.logger import setup_logger

from mask2former import add_maskformer2_config
from predictor import VisualizationDemo


# constants
WINDOW_NAME = "mask2former demo"


def setup_cfg(args):
    # load config from file and command-line arguments
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


def get_parser():
    parser = argparse.ArgumentParser(description="maskformer2 demo for builtin configs")
    parser.add_argument(
        "--config-file",
        default="configs/coco/panoptic-segmentation/maskformer2_R50_bs16_50ep.yaml",
        metavar="FILE",
        help="path to config file",
    )
    parser.add_argument("--webcam", action="store_true", help="Take inputs from webcam.")
    parser.add_argument("--video-input", help="Path to video file.")
    parser.add_argument(
        "--input",
        nargs="+",
        help="A list of space separated input images; "
        "or a single glob pattern such as 'directory/*.jpg'",
    )
    parser.add_argument(
        "--output",
        help="A file or directory to save output visualizations. "
        "If not given, will show output in an OpenCV window.",
    )

    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Minimum score for instance predictions to be shown",
    )
    parser.add_argument(
        "--opts",
        help="Modify config options using the command-line 'KEY VALUE' pairs",
        default=[],
        nargs=argparse.REMAINDER,
    )
    return parser


def test_opencv_video_format(codec, file_ext):
    with tempfile.TemporaryDirectory(prefix="video_format_test") as dir:
        filename = os.path.join(dir, "test_file" + file_ext)
        writer = cv2.VideoWriter(
            filename=filename,
            fourcc=cv2.VideoWriter_fourcc(*codec),
            fps=float(30),
            frameSize=(10, 10),
            isColor=True,
        )
        [writer.write(np.zeros((10, 10, 3), np.uint8)) for _ in range(30)]
        writer.release()
        if os.path.isfile(filename):
            return True
        return False


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    args = get_parser().parse_args()
    setup_logger(name="fvcore")
    logger = setup_logger()
    logger.info("Arguments: " + str(args))

    cfg = setup_cfg(args)

    demo = VisualizationDemo(cfg)

    class_names = demo.metadata.get("thing_classes", []) + demo.metadata.get("stuff_classes", [])
    sky_class_id = class_names.index("Sky") if "Sky" in class_names else -1
    sky_mask_th = 0.4
    # import pdb; pdb.set_trace()
    # 定义路面类别名称（根据你的class_names列表）
    road_class_names = [
        'Road', 'Service Lane', 'Parking', 'Pedestrian Area', 'Bike Lane',
        'Crosswalk - Plain', 'Lane Marking - Crosswalk', 'Lane Marking - General'
        # 'Crosswalk - Plain', 'Curb Cut', 'Lane Marking - Crosswalk', 'Lane Marking - General'
    ]
    # 解析路面类别ID（索引从0开始）
    road_class_ids = set([class_names.index(name) for name in road_class_names if name in class_names])  # 用set查询更快

    if args.input:
        if len(args.input) == 1:
            args.input = glob.glob(os.path.expanduser(args.input[0]))
            assert args.input, "The input path(s) was not found"
        for path in tqdm.tqdm(args.input, disable=not args.output):
            img = read_image(path, format="BGR")
            start_time = time.time()
            predictions, visualized_output = demo.run_on_image(img)
            image_name = os.path.basename(path)
            if "sem_seg" in predictions:
                sem_seg = predictions["sem_seg"].cpu().numpy()  # (C, H, W)：C=类别数，H/W=图像尺寸
                # 关键：取每个像素概率最高的类别（硬分类结果）
                pred_class_map = np.argmax(sem_seg, axis=0)  # (H, W)：每个像素值=预测类别ID
                # 生成路面掩码：预测类别ID在road_class_ids中 → 白色（255），否则黑色（0）
                road_mask = np.isin(pred_class_map, list(road_class_ids))
                road_mask_image = (road_mask * 255).astype(np.uint8)
                # 保存掩码
                road_mask_path = os.path.join(args.output, "road_masks")
                os.makedirs(road_mask_path, exist_ok=True)
                prefix = image_name.rsplit('.', 1)[0]
                cv2.imwrite(os.path.join(road_mask_path, prefix+'.png'), road_mask_image)


    # # 解析路面类别ID（索引从0开始）
    # road_class_ids = [class_names.index(name) for name in road_class_names if name in class_names]
    # road_mask_th = 0.4

    # if args.input:
    #     if len(args.input) == 1:
    #         args.input = glob.glob(os.path.expanduser(args.input[0]))
    #         assert args.input, "The input path(s) was not found"
    #     for path in tqdm.tqdm(args.input, disable=not args.output):
    #         # use PIL, to be consistent with evaluation
    #         img = read_image(path, format="BGR")
    #         start_time = time.time()
    #         predictions, visualized_output = demo.run_on_image(img)
    #         image_name = os.path.basename(path)
    #         if "sem_seg" in predictions:
    #             sem_seg = predictions["sem_seg"].cpu().numpy()  # (C, H, W) ，C 是类别数，H、W 是图像高、宽
    #             # 合并所有路面类别的掩码：只要任一路面类别概率>阈值，就视为路面
    #             road_mask = np.any([sem_seg[cls_id] > road_mask_th for cls_id in road_class_ids], axis=0)
    #             road_mask_image = (road_mask * 255).astype(np.uint8)
    #             road_mask_path = os.path.join(args.output, "road_masks")
    #             os.makedirs(road_mask_path, exist_ok=True)
    #             prefix = image_name.rsplit('.', 1)[0]
    #             cv2.imwrite(os.path.join(road_mask_path, prefix+'.png'), road_mask_image)
    # road_class_id = class_names.index("Road") if "Road" in class_names else -1
    # road_mask_th = 0.4

    # if args.input:
    #     if len(args.input) == 1:
    #         args.input = glob.glob(os.path.expanduser(args.input[0]))
    #         assert args.input, "The input path(s) was not found"
    #     for path in tqdm.tqdm(args.input, disable=not args.output):
    #         # use PIL, to be consistent with evaluation
    #         img = read_image(path, format="BGR")
    #         start_time = time.time()
    #         predictions, visualized_output = demo.run_on_image(img)
    #         image_name = os.path.basename(path)
    #         if "sem_seg" in predictions:
    #             sem_seg = predictions["sem_seg"].cpu().numpy()  # (C, H, W) ，C 是类别数，H、W 是图像高、宽
    #             # import pdb; pdb.set_trace()
    #             road_mask = sem_seg[road_class_id] > road_mask_th
    #             road_mask_image = (road_mask * 255).astype(np.uint8)
    #             road_mask_path = os.path.join(args.output, "road_masks")
    #             os.makedirs(road_mask_path, exist_ok=True)
    #             # import pdb; pdb.set_trace()
    #             prefix = image_name.rsplit('.', 1)[0]
    #             cv2.imwrite(os.path.join(road_mask_path, prefix+'.png'), road_mask_image)

                sky_mask = sem_seg[sky_class_id] > sky_mask_th
                sky_mask_image = (sky_mask * 255).astype(np.uint8)
                sky_mask_path = os.path.join(args.output, "sky_masks")
                os.makedirs(sky_mask_path, exist_ok=True)
                cv2.imwrite(os.path.join(sky_mask_path, prefix+'.png'), sky_mask_image)
            else:
                print("模型输出中未找到 sem_seg 字段，需检查输出结构")

            logger.info(
                "{}: {} in {:.2f}s".format(
                    path,
                    "detected {} instances".format(len(predictions["instances"]))
                    if "instances" in predictions
                    else "finished",
                    time.time() - start_time,
                )
            )

            if args.output:
                if os.path.isdir(args.output):
                    assert os.path.isdir(args.output), args.output
                    seg_res_path = os.path.join(args.output, "seg_res")
                    os.makedirs(seg_res_path, exist_ok=True)
                    out_filename = os.path.join(seg_res_path, image_name)
                else:
                    assert len(args.input) == 1, "Please specify a directory with args.output"
                    out_filename = args.output
                visualized_output.save(out_filename)
            else:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.imshow(WINDOW_NAME, visualized_output.get_image()[:, :, ::-1])
                if cv2.waitKey(0) == 27:
                    break  # esc to quit
    elif args.webcam:
        assert args.input is None, "Cannot have both --input and --webcam!"
        assert args.output is None, "output not yet supported with --webcam!"
        cam = cv2.VideoCapture(0)
        for vis in tqdm.tqdm(demo.run_on_video(cam)):
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.imshow(WINDOW_NAME, vis)
            if cv2.waitKey(1) == 27:
                break  # esc to quit
        cam.release()
        cv2.destroyAllWindows()
    elif args.video_input:
        video = cv2.VideoCapture(args.video_input)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames_per_second = video.get(cv2.CAP_PROP_FPS)
        num_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        basename = os.path.basename(args.video_input)
        codec, file_ext = (
            ("x264", ".mkv") if test_opencv_video_format("x264", ".mkv") else ("mp4v", ".mp4")
        )
        if codec == ".mp4v":
            warnings.warn("x264 codec not available, switching to mp4v")
        if args.output:
            if os.path.isdir(args.output):
                output_fname = os.path.join(args.output, basename)
                output_fname = os.path.splitext(output_fname)[0] + file_ext
            else:
                output_fname = args.output
            assert not os.path.isfile(output_fname), output_fname
            output_file = cv2.VideoWriter(
                filename=output_fname,
                # some installation of opencv may not support x264 (due to its license),
                # you can try other format (e.g. MPEG)
                fourcc=cv2.VideoWriter_fourcc(*codec),
                fps=float(frames_per_second),
                frameSize=(width, height),
                isColor=True,
            )
        assert os.path.isfile(args.video_input)
        for vis_frame in tqdm.tqdm(demo.run_on_video(video), total=num_frames):
            if args.output:
                output_file.write(vis_frame)
            else:
                cv2.namedWindow(basename, cv2.WINDOW_NORMAL)
                cv2.imshow(basename, vis_frame)
                if cv2.waitKey(1) == 27:
                    break  # esc to quit
        video.release()
        if args.output:
            output_file.release()
        else:
            cv2.destroyAllWindows()
