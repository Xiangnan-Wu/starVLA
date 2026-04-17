如何测试

单文件测试（需要 GPU + 预训练模型）：
python starVLA/model/framework/QwenIDM.py --config_yaml starVLA/config/training/starvla_idm.yaml

完整训练启动：
accelerate launch \
--config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
--num_processes 8 \
starVLA/training/train_starvla.py \
--config_yaml starVLA/config/training/starvla_idm.yaml \
--framework.name QwenIDM