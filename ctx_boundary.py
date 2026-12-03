"""Find the largest context that really loads for Qwen3.8-27B on 24 GB (between 32k and 48k).

The earlier ctx block showed 32k works, 48k runs out of GPU memory at load, and the "64k" rows were in fact
served at 8192 after a silent respawn (see FINDINGS #6). Each variant here is checked with the served-context
guard in bench2.sdk_variants, so a silent reload becomes an error row instead of a mislabeled measurement.
"""
import bench2

bench2.sdk_variants({f"ctx{k}k": dict(context_length=k * 1024, flash_attention=True) for k in (36, 40, 44, 48)},
                    "ctx_boundary")
bench2.lms_load()
