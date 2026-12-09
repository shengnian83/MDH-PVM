# Third-party resources

MDH-PVM uses the official [SAM2](https://github.com/facebookresearch/sam2) implementation at commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`. SAM2 is installed through `requirements.txt`; its upstream license and notices apply to that dependency.

The [HOT challenge organizers](https://www.hsitracking.com/contest/) provide the benchmark datasets and evaluation resources. Please follow their data terms and annotation updates.

The unmodified `configs/sam2.1/sam2.1_hiera_l.yaml` is copied from that SAM2 revision.
Its Apache-2.0 license is included in `configs/LICENSE`. The official builders resolve
the matching configuration from the installed SAM2 package; the local copy provides
a readable reference to the backbone settings.
