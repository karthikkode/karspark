# Audio-first take matcher

Recipe audio-compare:compare, public w2vbert-take-compare, port 10052, 8 GiB.
Reuses facebook/w2v-bert-2.0 at the revision already pinned in the registry
(da985ba0 prefix; full local source revision recorded with the existing weights fetch).
Image karspark/audio-compare:1.0.0-r1. Source clips remain unchanged.
Experimental candidate matching, not a calibrated filler/retake classifier.
