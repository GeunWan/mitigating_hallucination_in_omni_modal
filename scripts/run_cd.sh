# task: ser
# strategy: temporal_shuffling
# k-shots = 0
# alpha = [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5 1.6 1.7 1.8 1.9 2.0]

: << 'STOP'
for ALPHA in $(seq 0.1 0.1 2.0); do
    echo "===== START alpha=${ALPHA} =====" >&2

    python -u -m src.cli.run_inference \
        --task ser --strategy temporal_shuffling \
        --data-root /workspace/datasets --manifest-mode \
        --out results --k-shots 0 --seed 42 \
        --alpha $ALPHA

    echo "saved: alpha=${ALPHA}" >&2
done
echo "ALL DONE" >&2
STOP

# task: ser
# strategy: bias_collapse
# k-shots = 7
# alpha = [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0]

: << 'STOP'
for ALPHA in $(seq 0.1 0.1 1.0); do
    echo "===== START alpha=${ALPHA} =====" >&2

    python -u -m src.cli.run_inference \
        --task ser --strategy bias_label_collapse \
        --data-root /workspace/datasets --manifest-mode \
        --out results --k-shots 7 --seed 42 \
        --alpha $ALPHA

    echo "saved: alpha=${ALPHA}" >&2
done
echo "ALL DONE" >&2
STOP

# task: vsc
# strategy: highpass_tilt
# k-shots = 0
# alpha = [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5 1.6 1.7 1.8 1.9 2.0]

: << 'STOP'
for ALPHA in $(seq 0.1 0.1 2.0); do
    echo "===== START alpha=${ALPHA} =====" >&2

    python -u -m src.cli.run_inference \
        --task ser --strategy highpass_tilt \
        --data-root /workspace/datasets --manifest-mode \
        --out results --k-shots 0 --seed 42 \
        --alpha $ALPHA

    echo "saved: alpha=${ALPHA}" >&2
done
echo "ALL DONE" >&2
STOP

# task: vsc
# strategy: bias_collapse
# k-shots = 6
# alpha = [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0]

for ALPHA in $(seq 0.1 0.1 1.0); do
    echo "===== START alpha=${ALPHA} =====" >&2

    python -u -m src.cli.run_inference \
        --task vsc --strategy bias_label_collapse \
        --data-root /workspace/datasets --manifest-mode \
        --out results --k-shots 6 --seed 42 \
        --alpha $ALPHA

    echo "saved: alpha=${ALPHA}" >&2
done
echo "ALL DONE" >&2