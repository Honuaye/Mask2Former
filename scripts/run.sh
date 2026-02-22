# cd demo/
# python demo.py --config-file ../configs/coco/panoptic-segmentation/maskformer2_R50_bs16_50ep.yaml \
#   --input input1.jpg input2.jpg \
#   --opts MODEL.WEIGHTS /path/to/checkpoint_file


cd demo/

python demo.py --config-file ../configs/mapillary-vistas/semantic-segmentation/maskformer2_R50_bs16_300k.yaml   \
  --input ../data/waymo_tmp/*.png \
  --output  output_test_roadMask/   \
  --opts  MODEL.WEIGHTS /mnt/e/ws/wsl_ws/weights/mask2former/model_final_6c66d0.pkl \
  # --opts MODEL.WEIGHTS /home/yhh/ws/weights/mask2former/model_final_6c66d0.pkl \

# python demo.py --config-file ../configs/mapillary-vistas/semantic-segmentation/maskformer2_R50_bs16_300k.yaml   \
#   --input 000000_0.png   000000_1.png \
#   --output  output/   \
#   --opts MODEL.WEIGHTS /home/yhh/ws/weights/mask2former/model_final_6c66d0.pkl \


# /home/yhh/ws/segmentation/Mask2Former/data/waymo_tmp


# python demo.py --config-file ../configs/coco/panoptic-segmentation/maskformer2_R50_bs16_50ep.yaml \
#   --input 000000_0.png   000000_1.png \
#   --output  output/   \
#   --opts MODEL.WEIGHTS /home/yhh/ws/weights/mask2former/model_final_fa26ae.pkl \

# #   --input demo/000000_0.png   demo/000000_1.png \


