"""Download an openpi checkpoint into openpi's cache, anonymously.

openpi downloads gs://openpi-assets with gsutil, or with gcsfs when gsutil is
missing. On Colab, gcsfs picks up the VM's Google credentials and the public
bucket refuses them. An anonymous download avoids that. The files go where
openpi's maybe_download looks first, so serve_policy.py skips its own download.

    python download_checkpoint.py gs://openpi-assets/checkpoints/pi05_libero
"""

import os
import pathlib
import shutil
import sys
import time

import gcsfs

url = sys.argv[1] if len(sys.argv) > 1 else "gs://openpi-assets/checkpoints/pi05_libero"
cache = pathlib.Path(os.getenv("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser().resolve()
bucket_path = url[len("gs://"):].rstrip("/")
dest = cache / bucket_path

if dest.exists():
    print("already cached:", dest)
    sys.exit(0)

fs = gcsfs.GCSFileSystem(token="anon")
total = fs.du(bucket_path)
print("downloading %s (%.1f GB) -> %s" % (url, total / 1e9, dest))
partial = dest.with_suffix(".partial")
if partial.exists():
    shutil.rmtree(partial)
t0 = time.time()
fs.get(bucket_path + "/", str(partial) + "/", recursive=True)
partial.rename(dest)
print("done in %.0fs" % (time.time() - t0))
