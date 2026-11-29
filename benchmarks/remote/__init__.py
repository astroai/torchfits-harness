"""Remote lane (plan H10): local HTTP and S3-compatible servers, datasets, cases.

- ``netsim``: network profiles (latency, bandwidth cap) and a shared token bucket
- ``httpserver``: a throttled HTTP/1.1 file server with Range, ETag,
  Last-Modified, byte counters and fault injection
- ``proxy``: a throttling TCP proxy (put in front of MinIO) with byte counters
- ``minio``: start a local MinIO server and fill a bucket
- ``servers``: start the whole stack (``pixi run remote-servers``)
- ``datasets``: the remote datasets (large compressed image, MEF, large
  table, many small files)
- ``tools``: comparator discovery (s5cmd, aws, rclone, cp, rsync, fsspec...)
- ``tf_adapter``: the thin torchfits arm, feature-detected per API
- ``cases``: the ``remote`` suite for ``bench_ab``
- ``run``: ``pixi run bench-remote``

Nothing here imports torchfits at module level.
"""
