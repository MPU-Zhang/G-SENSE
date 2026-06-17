# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
COCO dataset which returns image_id for evaluation.

Mostly copy-paste from https://github.com/pytorch/vision/blob/13b35ff/references/detection/coco_utils.py
"""
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.utils.data
import torchvision
from PIL import Image, ImageDraw
from pycocotools import mask as coco_mask

import datasets.transforms as T
from .raw_coco import CocoDetection as tvCocoDetection

from torchvision.datasets import CocoDetection as FirstDataset
import os

class ValCocoDetection(FirstDataset):
    def __init__(self, img_folder, ann_file, transforms, return_masks):
        super(ValCocoDetection, self).__init__(img_folder, ann_file)
        self._transforms = transforms
        self.prepare = ConvertCocoPolysToMask(return_masks)

    def __getitem__(self, idx):
        img, target = super(FirstDataset, self).__getitem__(idx)
        image_id = self.ids[idx]
        target = {'image_id': image_id, 'annotations': target}
        img, target = self.prepare(img, target)
        if self._transforms is not None:
            img, target = self._transforms(img, target)
        return img, target

class CocoDetection(tvCocoDetection):
    def __init__(self, img_folder, ann_file, roi_folder, transforms, return_masks):
        super(CocoDetection, self).__init__(img_folder, ann_file)
        self._transforms = transforms
        self.roi_folder = roi_folder
        self.normalize = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
        self.normalize2 = T.Compose([
        T.ToTensor()
    ])
        self.prepare = ConvertCocoPolysToMask(return_masks)
    def _file_name_from_image_id(self, image_id: int) -> str:
        return self.coco.loadImgs(image_id)[0]["file_name"]

    def _read_roi_by_image_id(self, image_id: int):
        fname = self._file_name_from_image_id(image_id)     # e.g. "xxx/abc.png" or "abc.png"
        roi_path = os.path.join(self.roi_folder, fname)     # 保留相对目录结构
        roi = Image.open(roi_path).convert("L")
        roi = (np.array(roi) > 0).astype(np.uint8)          # {0,1}
        return torch.from_numpy(roi), roi_path
    
    def __getitem__(self, idx):
        CC_img,ML_img,CC_id,ML_id,CC_target,ML_target,patient_id = super(CocoDetection, self).__getitem__(idx)
        # 读取乳腺有效区域
        roi_cc, roi_cc_path = self._read_roi_by_image_id(CC_id)
        roi_ml, roi_ml_path = self._read_roi_by_image_id(ML_id)
        CC_target = {'image_id': CC_id, 'annotations': CC_target}
        ML_target = {'image_id': ML_id, 'annotations': ML_target}
        # target = {'image_id': image_id, 'annotations': target}
        # x y w h变为x y xmax ymax
        CC_img,CC_target = self.prepare(CC_img,CC_target)
        ML_img,ML_target = self.prepare(ML_img,ML_target)

        # print(type(CC_img))

        CC_img_o = CC_img
        ML_img_o = ML_img
        # CC_img_pil = CC_img_o  # 如果是 PIL Image


        # # 保存 PIL 图像
        # CC_img_pil.save('CC_img_original.jpg')
        # print(f"已保存原始图像，尺寸: {CC_img_pil.size}")
        CC_target_o = CC_target
        ML_target_o = ML_target
        CC_img_o,CC_target_o = self.normalize2(CC_img_o,CC_target_o)
        ML_img_o,ML_target_o = self.normalize2(ML_img_o,ML_target_o)
        # print(f"已保存原始图像，尺寸: {CC_img_o.shape}")
       
        # print("CC_target",CC_target)
        # img, target = self.prepare(img, target)

        match_bboxes=[]

        for cc_box, cc_id in zip(CC_target['boxes'], CC_target['bbox_ids']):
            for ml_box, ml_id in zip(ML_target['boxes'], ML_target['bbox_ids']):
                if cc_id==ml_id:
                    match_bboxes.append({"cc_box":cc_box,"ml_box":ml_box})

        # print("match_bboxes",match_bboxes)


        ml_img_list=[]
        cc_img_list=[]
        cc_box_list = []
        ml_box_list = []
        # orig_size_1 = CC_target["orig_size"]  # 获取原始图像尺寸
        # orig_size_2 = ML_target["orig_size"]
        # h1, w1 = orig_size_1[0], orig_size_1[1]  # 获取高度和宽度
        # h2, w2 = orig_size_2[0], orig_size_2[1]
        if len(CC_target['boxes'])!=0 and len(ML_target['boxes'])!=0:
            # print("CC_target",CC_target)
            # print("ML_target",ML_target)
            for obj in match_bboxes:
                cc_box=obj['cc_box']
                # print("cc_box",obj['cc_box'])
                ml_box=obj['ml_box']
                cc_box_list.append(cc_box)
                ml_box_list.append(ml_box)
                cc_croped=CC_img.crop((int(cc_box[0]), int(cc_box[1]), int(cc_box[2]), int(cc_box[3])))
                # print("cc_croped",cc_croped)
                ml_croped=ML_img.crop((int(ml_box[0]), int(ml_box[1]), int(ml_box[2]), int(ml_box[3])))
                # print("ml_croped",ml_croped)
                cc_croped = cc_croped.resize((128,128), Image.BILINEAR)  # 使用高质量的抗锯齿算法
                ml_croped=ml_croped.resize((128,128), Image.BILINEAR)

                cc_croped,_=self.normalize(cc_croped,target=None)
                ml_croped,_=self.normalize(ml_croped,target=None)
                cc_img_list.append(cc_croped)
                ml_img_list.append(ml_croped)

            #     numpy_image = cc_croped.cpu().numpy()
            #     # 调整维度顺序 (C, H, W) → (H, W, C)
            #     numpy_image = numpy_image.transpose(1, 2, 0)


            #     # 转换为0-255范围的uint8类型
            #     numpy_image = (numpy_image * 255).astype(np.uint8)
            #     # 注意OpenCV使用BGR通道顺序
            #     bgr_image = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2BGR)
                

            # cv2.imwrite(r"crop_image.png", bgr_image)

        if self._transforms is not None:
            CC_img, CC_target = self._transforms(CC_img, CC_target)
            ML_img, ML_target = self._transforms(ML_img, ML_target)
            CC_target_1 = CC_target
            ML_target_1 = ML_target
        CC_img, CC_target = self.normalize(CC_img, CC_target)
        ML_img, ML_target = self.normalize(ML_img, ML_target)

        # return CC_img,ML_img,CC_target,ML_target,cc_img_list,ml_img_list,cc_box_list, ml_box_list,CC_img_o, ML_img_o, CC_target_o, ML_target_o
        return CC_img,ML_img,CC_target,ML_target,cc_box_list, ml_box_list,CC_img_o, ML_img_o, CC_target_1, ML_target_1,roi_cc, roi_ml

def convert_coco_poly_to_mask(segmentations, height, width):
    masks = []
    for polygons in segmentations:
        rles = coco_mask.frPyObjects(polygons, height, width)
        mask = coco_mask.decode(rles)
        if len(mask.shape) < 3:
            mask = mask[..., None]
        mask = torch.as_tensor(mask, dtype=torch.uint8)
        mask = mask.any(dim=2)
        masks.append(mask)
    if masks:
        masks = torch.stack(masks, dim=0)
    else:
        masks = torch.zeros((0, height, width), dtype=torch.uint8)
    return masks


class ConvertCocoPolysToMask(object):
    def __init__(self, return_masks=False):
        self.return_masks = return_masks

    def __call__(self, image, target):
        w, h = image.size

        image_id = target["image_id"]
        image_id = torch.tensor([image_id])

        anno = target["annotations"]

        anno = [obj for obj in anno if 'iscrowd' not in obj or obj['iscrowd'] == 0]
        bbox_ids=[obj["bbox_id"] for obj in anno]

        boxes = [obj["bbox"] for obj in anno]
        # guard against no boxes via resizing
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)

        classes = [obj["category_id"] for obj in anno]
        classes = torch.tensor(classes, dtype=torch.int64)

        if self.return_masks:
            segmentations = [obj["segmentation"] for obj in anno]
            masks = convert_coco_poly_to_mask(segmentations, h, w)

        keypoints = None
        if anno and "keypoints" in anno[0]:
            keypoints = [obj["keypoints"] for obj in anno]
            keypoints = torch.as_tensor(keypoints, dtype=torch.float32)
            num_keypoints = keypoints.shape[0]
            if num_keypoints:
                keypoints = keypoints.view(num_keypoints, -1, 3)

        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        classes = classes[keep]
        if self.return_masks:
            masks = masks[keep]
        if keypoints is not None:
            keypoints = keypoints[keep]

        target = {}
        target["boxes"] = boxes
        target["labels"] = classes
        if self.return_masks:
            target["masks"] = masks
        target["image_id"] = image_id
        if keypoints is not None:
            target["keypoints"] = keypoints

        # for conversion to coco api
        area = torch.tensor([obj["area"] for obj in anno])
        iscrowd = torch.tensor([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno])
        target["area"] = area[keep]
        target["iscrowd"] = iscrowd[keep]

        target["orig_size"] = torch.as_tensor([int(h), int(w)])
        target["size"] = torch.as_tensor([int(h), int(w)])
        target["bbox_ids"]=torch.as_tensor(bbox_ids)


        return image, target


def make_coco_transforms(image_set,seed=None):

    # normalize = T.Compose([
    #     T.ToTensor(),
    #     # T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # ])

    scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]

    if image_set == 'train':
        return T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomSelect(
                T.RandomResize(scales, max_size=1333),
                T.Compose([
                    T.RandomResize([400, 500, 600]),
                    T.RandomSizeCrop(384, 600),
                    T.RandomResize(scales, max_size=1333),
                ])
            )
            # normalize,
        ])

    if image_set == 'val':
        return T.Compose([
            T.RandomResize([800], max_size=1333),
            T.Compose([
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                ])
        ])

    raise ValueError(f'unknown {image_set}')


def build(image_set, args):
    root = Path(args.coco_path)
    assert root.exists(), f'provided COCO path {root} does not exist'
    mode = 'instances'
    PATHS = {
        "train": (root / "train2017", root / "annotations" / f'{mode}_train2017.json'),
        "val": (root / "val2017", root / "annotations" / f'{mode}_val2017.json'),
    }

    img_folder, ann_file = PATHS[image_set]
    roi_folder = Path("/mnt/gemlab_data_3/zhangyixuan/cbis/roi_masks")
    if image_set == 'train':
        dataset = CocoDetection(img_folder, ann_file, roi_folder, transforms=make_coco_transforms(image_set),
                                return_masks=args.masks)
    else:
        dataset = ValCocoDetection(img_folder, ann_file, transforms=make_coco_transforms(image_set),
                                return_masks=args.masks)

    return dataset
