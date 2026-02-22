cd demo/

data_path=$1
echo $data_path
# /home/yhh/ws/reconstruct/drivestudio/data/waymo/processed/training/002/
# /home/yhh/ws/reconstruct/drivestudio/data/waymo/processed/training/049/
# /home/yhh/ws/reconstruct/drivestudio/data/waymo/processed/training/090/
# /home/yhh/ws/reconstruct/drivestudio/data/waymo/processed/training/096/
# /home/yhh/ws/reconstruct/drivestudio/data/waymo/processed/training/121/

python demo.py --config-file ../configs/mapillary-vistas/semantic-segmentation/maskformer2_R50_bs16_300k.yaml   \
  --input $data_path/images/*.jpg \
  --output  $data_path  \
  --opts  MODEL.WEIGHTS /mnt/e/ws/wsl_ws/weights/mask2former/model_final_6c66d0.pkl \
  # --opts MODEL.WEIGHTS /home/yhh/ws/weights/mask2former/model_final_6c66d0.pkl \


# # python demo.py --config-file ../configs/mapillary-vistas/semantic-segmentation/maskformer2_R50_bs16_300k.yaml   \
# #   --input /home/yhh/ws/reconstruct/drivestudio/data/waymo/processed/training/044/images/*.jpg \
# #   --output  /home/yhh/ws/reconstruct/drivestudio/data/waymo/processed/training/044/   \
# #   --opts MODEL.WEIGHTS /home/yhh/ws/weights/mask2former/model_final_6c66d0.pkl \


# python demo.py --config-file ../configs/mapillary-vistas/semantic-segmentation/maskformer2_R50_bs16_300k.yaml   \
#   --input /home/yhh/ws/reconstruct/drivestudio/data/waymo/processed/training/002/images/*.jpg \
#   --output  /home/yhh/ws/reconstruct/drivestudio/data/waymo/processed/training/002/  \
#   --opts MODEL.WEIGHTS /home/yhh/ws/weights/mask2former/model_final_6c66d0.pkl \

  