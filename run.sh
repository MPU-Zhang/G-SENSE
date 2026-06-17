# mkdir detr-cbis-1
# python -u main.py --dataset_file "coco" --coco_path "/mnt/gemlab_data_3/zhangyixuan/cbis/" --epoch 100 --lr=5e-5 --batch_size=4 --num_workers=2 --output_dir="detr-cbis-1" --resume="detr-cbis-1/checkpoint0009.pth" > detr-cbis-1/train.log
mkdir detr-cbis-6
python -u main.py --dataset_file "coco" --coco_path "/mnt/gemlab_data_3/zhangyixuan/cbis/" --epoch 300 --lr=1e-4 --batch_size=4 --num_workers=2 --output_dir="detr-cbis-6" --resume="detr-r50_2.pth" > detr-cbis-6/train.log
