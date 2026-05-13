# SER audio negative (temporal shuffling)
# change chunk-sec

python src/audio/generate_temporal_shuffling.py \
      --chunk-sec 0.2 --seed 42

# VSC audio negative (highpass spectral tilt)
# change cutoff-freq & tilt-coeff

# python src/audio/generate_highpass_tilt.py \
#      --cutoff-freq 4000.0 \
#      --tilt-coeff 0.90 \
#      --overwrite