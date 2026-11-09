# Acoustic take comparison

Image karspark/audio-compare:1.0.0-r1, based on audio-listener r2.
Uses the existing pinned facebook/w2v-bert-2.0 weights, no new download.
Two audio inputs -> centered phonetic feature similarity via subsequence DTW.
No transcription, language generation, or speech synthesis. A matching interval is
an acoustic candidate, not proof that meaning or a factual correction is preserved.
Layer 12 and warp penalty .08 are explicit experimental settings; calibrate on real pairs.
