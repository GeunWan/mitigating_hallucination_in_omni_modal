# task: ser
# strategy: zero_shot, temporal_shuffling
# k-shots = 0

# python -m src.cli.run_inference \
#    --task ser --strategy zero_shot \
#    --data-root /workspace/datasets --manifest-mode \
#    --out results --k-shots 0 --seed 42

# python -m src.cli.run_inference \
#    --task ser --strategy temporal_shuffling \
#    --data-root /workspace/datasets --manifest-mode \
#    --out results --k-shots 0 --seed 42

# task: ser
# strategy: bias_collapse
# k-shots = 7

# python -m src.cli.run_inference \
#    --task ser --strategy bias_label_collapse \
#    --data-root /workspace/datasets --manifest-mode \
#    --out results --k-shots 7 --seed 42

# task: vsc
# strategy: zero_shot, highpass_tilt
# k-shots = 0

# python -m src.cli.run_inference \
#    --task vsc --strategy zero_shot \
#    --data-root /workspace/datasets --manifest-mode \
#    --out results --k-shots 0 --seed 42

# python -m src.cli.run_inference \
#    --task vsc --strategy highpass_tilt \
#    --data-root /workspace/datasets --manifest-mode \
#    --out results --k-shots 0 --seed 42

# task: vsc
# strategy: bias_collapse
# k-shots = 6

python -m src.cli.run_inference \
    --task vsc --strategy bias_label_collapse \
    --data-root /workspace/datasets --manifest-mode \
    --out results --k-shots 6 --seed 42