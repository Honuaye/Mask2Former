
cd demo/

# python demo.py --config-file ../configs/mapillary-vistas/semantic-segmentation/maskformer2_R50_bs16_300k.yaml   \
#   --input /home/yhh/ws/reconstruct/drivestudio/data/waymo/processed/training/044/images/*.jpg \
#   --output  /home/yhh/ws/reconstruct/drivestudio/data/waymo/processed/training/044/   \
#   --opts MODEL.WEIGHTS /home/yhh/ws/weights/mask2former/model_final_6c66d0.pkl \


python demo.py --config-file ../configs/mapillary-vistas/semantic-segmentation/maskformer2_R50_bs16_300k.yaml   \
  --input /home/yhh/ws/reconstruct/street_gaussians/data/1.reconstruct/waymo/002/images/*.png \
  --output  /home/yhh/ws/reconstruct/street_gaussians/data/1.reconstruct/waymo/002   \
  --opts MODEL.WEIGHTS /home/yhh/ws/weights/mask2former/model_final_6c66d0.pkl \

